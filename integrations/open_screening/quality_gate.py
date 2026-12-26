"""Reviewed detector fusion and anchored pose. Retain raw evidence separately."""

from copy import deepcopy

POLICY = "reviewed-fusion-20261216-v2"
CORE = {
    "person": "person",
    "rider": "person",
    "car": "car",
    "bus": "car",
    "truck": "truck",
    "bike": "two_wheeler",
    "motor": "two_wheeler",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
}


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - overlap
    return overlap / total if total else 0.0


def review_perception(raw):
    """Tune on reviewed examples; independent checks remain explicitly limited."""
    p = deepcopy(raw)
    frames = {f["sourceFrameIndex"]: f for f in p["frames"]}
    world = {f["frameRef"]: f for f in p["open_vocabulary"]}
    bdd = {f["sourceFrameIndex"]: f for f in p["bdd"]}
    rejected = []

    def world_matches(box, frame, row, tag, threshold):
        w, h = frame["size"]
        bw, bh = row["size"]
        scaled = [
            box["bbox"][0] * w / bw,
            box["bbox"][1] * h / bh,
            box["bbox"][2] * w / bw,
            box["bbox"][3] * h / bh,
        ]
        return any(
            b["tag"] == tag and b["score"] >= threshold and iou(scaled, b["bbox"]) >= 0.25
            for b in world[frame["frameRef"]]["objects"]
        )

    from collections import Counter

    strong_cars = Counter(
        b.get("track_id")
        for row in p["bdd"]
        for b in row["objects"]
        if b["label"] in ["car", "bus"] and b["score"] >= 0.65 and b.get("track_id") is not None
    )
    persistent_cars = {identity for identity, n in strong_cars.items() if n >= 3}
    confirmed_trucks = set()
    for index, frame in frames.items():
        row = bdd.get(index)
        if row:
            for b in row["objects"]:
                if (
                    b["label"] == "truck"
                    and b["score"] >= 0.45
                    and world_matches(b, frame, row, "truck", 0.35)
                    and b.get("track_id") is not None
                ):
                    confirmed_trucks.add(b["track_id"])
    for row in p["bdd"]:
        accepted = []
        frame = frames.get(row["sourceFrameIndex"])
        for b in row["objects"]:
            tag = CORE.get(b["label"])
            score = b["score"]
            keep = score >= (0.35 if tag == "person" else 0.45 if tag in ["car", "truck"] else 0.25)
            if tag == "car" and not keep and score >= 0.30 and b.get("track_id") in persistent_cars:
                keep = True
            if tag == "car" and not keep and frame:
                keep = score >= 0.25 and world_matches(b, frame, row, "car", 0.30)
            if tag == "truck":
                keep = score >= 0.45 and (
                    b.get("track_id") in confirmed_trucks
                    or bool(frame and world_matches(b, frame, row, "truck", 0.35))
                )
            if keep:
                accepted.append(b)
            else:
                rejected.append(
                    {
                        "tool": "BDD",
                        "frame": row["sourceFrameIndex"],
                        "label": b["label"],
                        "score": score,
                        "reason": "reviewed threshold or truck cross-check not met",
                    }
                )
        row["objects"] = accepted
    for row in p["open_vocabulary"]:
        accepted = []
        frame = next(f for f in p["frames"] if f["frameRef"] == row["frameRef"])
        dense = bdd.get(frame["sourceFrameIndex"])
        for b in row["objects"]:
            threshold = 0.30 if b["tag"] == "car" else 0.25
            keep = b["score"] >= threshold
            if b["tag"] == "truck":

                def match(tr):
                    w, h = frame["size"]
                    bw, bh = dense["size"]
                    scaled = [
                        tr["bbox"][0] * w / bw,
                        tr["bbox"][1] * h / bh,
                        tr["bbox"][2] * w / bw,
                        tr["bbox"][3] * h / bh,
                    ]
                    return tr["label"] == "truck" and tr["score"] >= 0.45 and iou(scaled, b["bbox"]) >= 0.25

                keep = keep and bool(dense and any(match(tr) for tr in dense["objects"]))
            if keep:
                accepted.append(b)
            else:
                rejected.append(
                    {
                        "tool": "World",
                        "frameRef": row["frameRef"],
                        "label": b["label"],
                        "score": b["score"],
                        "reason": "reviewed threshold or truck cross-check not met",
                    }
                )
        row["objects"] = accepted
    valid_ids = {b["track_id"] for r in p["bdd"] for b in r["objects"] if b.get("track_id") is not None}
    p["tracks"] = [t for t in p["tracks"] if t["id"] in valid_ids]
    # Pose never supplies person identity; infer anew only within detector anchors.
    p["poses"] = [
        {"frameRef": f["frameRef"], "people": [], "status": "awaiting_anchored_inference"}
        for f in p["frames"]
    ]
    p["quality_review"] = {
        "policy": POLICY,
        "raw_predictions_retained": True,
        "pose_can_create_person": False,
        "grounding_role": "diagnostic_only",
        "rejected": rejected,
    }
    return p


def person_anchors(p, frame):
    refs = []
    w, h = frame["size"]
    for row in p["open_vocabulary"]:
        if row["frameRef"] == frame["frameRef"]:
            refs.extend(
                {"bbox": b["bbox"], "score": b["score"], "tool": "YOLO-World"}
                for b in row["objects"]
                if (b["tag"] == "person" and b["score"] >= 0.25)
                or (b["label"] == "person riding a bicycle" and b["score"] >= 0.4)
            )
    for row in p["bdd"]:
        if row["sourceFrameIndex"] != frame["sourceFrameIndex"]:
            continue
        bw, bh = row["size"]
        refs.extend(
            {
                "bbox": [
                    b["bbox"][0] * w / bw,
                    b["bbox"][1] * h / bh,
                    b["bbox"][2] * w / bw,
                    b["bbox"][3] * h / bh,
                ],
                "score": b["score"],
                "tool": "BDD YOLO",
            }
            for b in row["objects"]
            if b["label"] in ["person", "rider"] and b["score"] >= 0.35
        )
    kept = []
    for b in sorted(refs, key=lambda x: -x["score"]):
        if not any(iou(b["bbox"], k["bbox"]) > 0.55 for k in kept):
            kept.append(b)
    return kept
