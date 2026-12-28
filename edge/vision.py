"""Local perception for a single immutable video window."""

import hashlib
import json
import math
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageOps

from integrations.open_screening.capabilities import load
from integrations.open_screening.motion import camera_affine
from integrations.open_screening.quality_gate import (
    iou,
    person_anchors,
    review_perception,
)
from integrations.open_screening.rule_observation import observation
from integrations.open_screening.zoom_people import select_candidates
from integrations.stream_agent.scheduler import atomic_json

from .models import ROOT, detect

VOCAB = json.loads((ROOT / "config/world-vocabulary.json").read_text())


def read_frame(cap, index):
    if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f"无法定位帧 {index}")
    ok, image = cap.read()
    if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index - 1) > 0.5:
        raise ValueError(f"解码失败或帧号不符 {index}")
    return image


def indices(window, fps):
    first = math.ceil(window["start"] * fps - 1e-6)
    end = math.ceil(window["end"] * fps - 1e-6)
    seq = list(range(first, end, max(1, round(fps / 4))))
    if not seq:
        raise ValueError("窗口内没有完整帧")
    keys = sorted(set(int(i) for i in np.linspace(0, len(seq) - 1, 6).round()))
    return seq, [seq[i] for i in keys]


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise IOError("JPEG 编码失败")
    path.write_bytes(jpg.tobytes())
    return hashlib.sha256(jpg).hexdigest()


def trigger_frames(video, window, fps, out):
    """Original discovery sampling cadence including the last valid frame."""
    first = math.ceil(window["start"] * fps - 1e-6)
    last = math.ceil(window["end"] * fps - 1e-6) - 1
    keys = sorted(set(range(first, last + 1, max(1, round(fps / 2)))) | {last})
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        for idx in keys:
            path = out / f"trigger-{idx}.jpg"
            sha = save_image(path, read_frame(cap, idx))
            frames.append(
                {
                    "frameRef": window["id"] + ":" + str(idx),
                    "sourceFrameIndex": idx,
                    "sourceSeconds": idx / fps,
                    "path": path.name,
                    "sha256": sha,
                }
            )
    finally:
        cap.release()
    return frames


def track_rows(rows, frame_rate=4):
    import supervision as sv

    tracker = sv.ByteTrack(frame_rate=frame_rate)
    for row in rows:
        boxes = row["objects"]
        for b in boxes:
            b["track_id"] = None
        det = sv.Detections(
            xyxy=np.asarray([b["bbox"] for b in boxes], np.float32).reshape(-1, 4),
            confidence=np.asarray([b["score"] for b in boxes], np.float32),
            class_id=np.asarray([b["class_id"] for b in boxes], int),
            data={"index": np.arange(len(boxes))},
        )
        tracked = tracker.update_with_detections(det)
        if len(tracked):
            for idx, identity in zip(tracked.data["index"], tracked.tracker_id):
                boxes[int(idx)]["track_id"] = int(identity)
    return rows


def tracks_for(rows, motion):
    histories = defaultdict(list)
    for ordinal, (row, flow) in enumerate(zip(rows, motion)):
        for b in row["objects"]:
            identity = b.get("track_id")
            if identity is None:
                continue
            history = histories[identity]
            x, y, r, s = b["bbox"]
            center = np.array([(x + r) / 2, (y + s) / 2])
            residual = None
            if history and history[-1][0] == ordinal - 1 and flow["affine"]:
                residual = float(
                    np.linalg.norm(center - np.asarray(flow["affine"]) @ np.r_[history[-1][1], 1])
                    / max(20, s - y)
                )
            history.append((ordinal, center, b["label"], residual))
    tracks = []
    for identity, history in histories.items():
        valid = [h[3] for h in history if h[3] is not None]
        value = float(np.median(valid)) if len(valid) >= 5 else None
        state = (
            "unknown"
            if value is None
            else ("moving" if value > 0.05 else "stationary" if value < 0.02 else "unknown")
        )
        tracks.append(
            dict(
                id=identity,
                label=Counter(h[2] for h in history).most_common(1)[0][0],
                samples=len(history),
                motion_samples=len(valid),
                state=state,
                median_residual_per_height=value,
            )
        )
    return tracks


def world_boxes(graph, image, known_person):
    if graph.spec["labels"] != VOCAB["names"]:
        raise ValueError("World 词表不匹配")
    h, w = image.shape[:2]

    def region(left, top, right, bottom):
        for b in detect(graph, image[top:bottom, left:right], 0.08):
            b["tag"] = VOCAB["tags"][b["class_id"]]
            a, y, c, d = b["bbox"]
            if c - a < 5 or d - y < 5:
                continue
            b["bbox"] = [a + left, y + top, c + left, d + top]
            yield b

    boxes = list(region(0, 0, w, h))
    if w >= 1000:
        boxes.extend(region(0, 0, int(0.65 * w), h))
        boxes.extend(region(int(0.35 * w), 0, w, h))
    kept = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        if not any(k["tag"] == b["tag"] and iou(k["bbox"], b["bbox"]) > 0.55 for k in kept):
            kept.append(b)
    anchors = [b for b in kept if b["tag"] in ("two_wheeler", "wheelchair") and b["score"] >= 0.25]
    if (
        w >= 800
        and anchors
        and not known_person
        and not any(b["tag"] == "person" and b["score"] >= 0.25 for b in kept)
    ):
        zoom = [
            b
            for y in [0, 0.35]
            for x in [0, 0.22, 0.44]
            for b in region(int(x * w), int(y * h), min(w, int((x + 0.56) * w)), min(h, int((y + 0.65) * h)))
            if b["label"] in ("person", "person riding a bicycle") and b["score"] >= 0.4
        ]
        kept.extend(select_candidates(zoom, anchors))
    return kept


def pose_people(graph, image, anchors):
    h, w = image.shape[:2]
    people = []
    for anchor in anchors:
        x, y, r, s = anchor["bbox"]
        pad = 0.12 * max(r - x, s - y)
        l, t = max(0, int(x - pad)), max(0, int(y - pad))
        patch = image[t : min(h, int(s + pad)), l : min(w, int(r + pad))]
        if patch.shape[0] < 24 or patch.shape[1] < 16:
            continue
        for item in detect(graph, patch, 0.35):
            a, b, c, d = item["bbox"]
            box = [a + l, b + t, c + l, d + t]
            points = [[u + l, v + t, p] for u, v, p in item["keypoints"]]
            if iou(box, anchor["bbox"]) < 0.25 or sum(k[2] >= 0.4 for k in points) < 6:
                continue
            if any(iou(box, p["bbox"]) > 0.6 for p in people):
                continue
            people.append(dict(bbox=box, keypoints=points, anchored=True, score=item["score"], anchor=anchor))
    return people


def scene_views(graph, image):
    w, h = image.size
    views = [("whole", ImageOps.pad(image, (max(w, h),) * 2, color=(128, 128, 128)))]
    if w >= 1.2 * h:
        views.extend(
            [
                ("left", image.crop((0, 0, max(h, int(w * 0.65)), h))),
                ("right", image.crop((min(w - h, int(w * 0.35)), 0, w, h))),
            ]
        )
    results = []
    for name, v in views:
        rgb = np.asarray(ImageOps.fit(v, (224, 224), method=Image.Resampling.BICUBIC)) / 255
        vector = graph((rgb - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711])
        norm = np.linalg.norm(vector)
        if norm < 1e-8:
            raise ValueError("无效 CLIP 向量")
        cosine = np.asarray(graph.spec["prompts"], np.float32) @ (vector / norm)
        prob = np.exp((cosine - cosine.max()) * graph.spec["scale"])
        prob /= prob.sum()
        scores = defaultdict(float)
        sims = defaultdict(lambda: -1.0)
        for label, p, c in zip(graph.spec["labels"], prob, cosine):
            scores[label] += float(p)
            sims[label] = max(sims[label], float(c))
        results.append(dict(view=name, relative_scores=dict(scores), cosine_scores=dict(sims)))
    return results


def segment(graph, image):
    rgb = np.asarray(image.resize((graph.side,) * 2, Image.Resampling.BILINEAR)) / 255
    logits = graph((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
    # Interpolate one channel at a time to bound memory for large frames.
    best = np.full((image.height, image.width), -np.inf, np.float32)
    mask = np.zeros(best.shape, np.uint8)
    for i, channel in enumerate(logits):
        plane = cv2.resize(channel, image.size)
        mask[plane > best] = i
        np.maximum(best, plane, out=best)
    return {label: round(float((mask == i).mean()), 6) for i, label in enumerate(graph.spec["labels"])}


def perceive(video, window, fps, graphs, out, use_negative=False):
    seq, keys = indices(window, fps)
    data = {
        "input": {**window, "kind": "video_window"},
        "frames": [],
        "bdd": [],
        "motion": [],
        "open_vocabulary": [],
        "poses": [],
        "tracks": [],
    }
    previous = None
    prev_boxes = []
    cap = cv2.VideoCapture(str(video))
    try:
        for idx in seq:
            frame = read_frame(cap, idx)
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / max(w, h))
            small = cv2.resize(frame, None, fx=scale, fy=scale)
            boxes = detect(graphs["bdd"], small)
            matrix, quality = (
                camera_affine(previous, small, prev_boxes)
                if previous is not None
                else (None, {"valid": False})
            )
            data["motion"].append(
                dict(sourceFrameIndex=idx, affine=matrix.tolist() if matrix is not None else None, **quality)
            )
            data["bdd"].append(
                dict(
                    sourceFrameIndex=idx,
                    sourceSeconds=idx / fps,
                    objects=boxes,
                    size=list(small.shape[1::-1]),
                )
            )
            previous, prev_boxes = small, [b["bbox"] for b in boxes]
            if idx not in keys:
                continue
            path = out / f"frame-{idx}.jpg"
            sha = save_image(path, frame)
            ref = f"{window['id']}:{idx}"
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            quality = dict(
                mean_luma=float(gray.mean()),
                sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                clipped_fraction=float(((gray < 12) | (gray > 245)).mean()),
            )
            data["frames"].append(
                dict(
                    sourceFrameIndex=idx,
                    frameRef=ref,
                    sourceSeconds=idx / fps,
                    path=path.name,
                    size=[w, h],
                    quality=quality,
                    sha256=sha,
                )
            )
            known = any(b["label"] in ("person", "rider") and b["score"] >= 0.35 for b in boxes)
            world = world_boxes(graphs["world"], cv2.imread(str(path)), known)
            data["open_vocabulary"].append(dict(frameRef=ref, size=[w, h], objects=world))
    finally:
        cap.release()
    track_rows(data["bdd"])
    data["tracks"] = tracks_for(data["bdd"], data["motion"])
    atomic_json(out / "perception-raw.json", data)
    p = review_perception(data)
    scene = {"capability_registry_ref": load()["reference"], "frames": []}
    seg = {"tool": graphs["segment"].spec.get("description", "SegFormer-B0 Cityscapes"), "frames": []}
    for f, row in zip(p["frames"], p["poses"]):
        ref = f["frameRef"]
        image = cv2.imread(str(out / f["path"]))
        row.update(people=pose_people(graphs["pose"], image, person_anchors(p, f)), status="completed")
        pil = Image.fromarray(image[:, :, ::-1])
        views = scene_views(graphs["scene"], pil)
        scores = {k: max(v["relative_scores"][k] for v in views) for k in views[0]["relative_scores"]}
        scene["frames"].append(dict(frameRef=ref, views=views, scores=scores))
        fractions = (
            segment(graphs["segment"], pil)
            if not hasattr(graphs["segment"], "fractions")
            else graphs["segment"].fractions(pil)
        )
        seg["frames"].append(dict(frameRef=ref, fractions=fractions))
    atomic_json(out / "perception.json", p)
    atomic_json(out / "scene.json", scene)
    atomic_json(out / "segmentation.json", seg)
    result = observation(p, scene, seg)
    if not use_negative:
        # A change of graph, resolution or quantization invalidates negative calibration.
        for dim in ("objects", "behaviors", "scenes"):
            for item in result[dim].values():
                for v in [item, *item.get("by_subject", {}).values()]:
                    if v["state"] == "absent":
                        v.update(
                            state="unknown", reason="端侧漏检率尚未验证", negative_coverage_validated=False
                        )
                    if "count_covered" in v:
                        v["count_covered"] = False
    result["negative_rules_enabled"] = use_negative
    atomic_json(out / "observation.json", result)
    return result, p["frames"]
