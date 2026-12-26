"""Align local classifier/detector/tracker outputs to a finite tool vocabulary."""

import math
from collections import defaultdict

from integrations.open_screening.capabilities import digest, load

BDD = {
    "person": ["person", "rider"],
    "car": ["car", "bus"],
    "truck": ["truck"],
    "two_wheeler": ["bike", "motor", "rider"],
    "traffic_sign": ["traffic sign"],
    "traffic_light": ["traffic light"],
}
SEG = {
    "pavement": ["road", "sidewalk"],
    "building": ["building"],
    "wall": ["wall"],
    "barrier": ["fence"],
    "plant": ["vegetation"],
}
SUBTYPES = {
    "traffic sign": "traffic_sign",
    "traffic light": "traffic_light",
    "store sign": "shop_sign",
    "billboard": "billboard",
    "street lamp": "street_light",
}
SUBJECT_LABEL = {
    "person": "person",
    "rider": "person",
    "car": "car",
    "bus": "car",
    "truck": "truck",
    "bike": "two_wheeler",
    "motor": "two_wheeler",
}


def observation(perception, scene, segmentation, grounding=None):
    registry = load()
    cfg = registry["content"]
    dims = cfg["dimensions"]
    frames = perception["frames"]
    refs = [f["frameRef"] for f in frames]
    if (
        scene.get("scene_options_hash") != digest(dims["scenes"])
        and scene.get("capability_registry_ref") != registry["reference"]
    ):
        raise ValueError("场景工具输出与当前工具选项版本不一致")
    quality = bool(frames)
    for f in frames:
        q = f.get("quality", {})
        p = cfg["quality"]
        quality = (
            quality
            and bool(q)
            and min(f["size"]) >= p["min_side_px"]
            and q["mean_luma"] >= p["min_mean_luma"]
            and q["sharpness"] >= p["min_sharpness"]
            and q["clipped_fraction"] <= p["max_clipped_fraction"]
        )
    if perception["input"]["kind"] == "video_window":
        times = [f["sourceSeconds"] for f in perception["bdd"]]
        duration = perception["input"]["end"] - perception["input"]["start"]
        quality = quality and bool(times) and max(times) - min(times) >= 0.75 * duration
    expected = set(refs)
    primary_complete = (
        bool(perception["bdd"])
        and {f["frameRef"] for f in perception["open_vocabulary"]} == expected
        and {f["frameRef"] for f in perception["poses"]} == expected
    )
    quality = quality and primary_complete

    def state(value, reason, evidence=(), **extra):
        return {"state": value, "reason": reason, "evidence_refs": list(evidence), **extra}

    out = {d: {t: state("unknown", "尚无可用工具输出") for t in options} for d, options in dims.items()}
    out.update(
        capability_registry_ref=registry["reference"],
        quality_passed=bool(quality),
        input_ref=perception["input"]["id"],
    )

    def missing(dim, tag, reason, **kw):
        if quality and dims[dim][tag]["missing_mode"] == "label_miss":
            return state(
                "absent",
                reason,
                refs,
                negative_coverage_validated=True,
                coverage="configured_tool_label",
                **kw,
            )
        return state(
            "unknown",
            "工具不支持缺失判断或画面质量不足，保留条件",
            refs,
            coverage=dims[dim][tag]["missing_mode"],
            **kw,
        )

    # All scene labels come from the same classifier vocabulary. Region/time
    # union preserves briefly visible secondary scenes instead of top-1 only.
    scene_cfg = cfg["scene_matching"]
    scene_rows = {f["frameRef"]: f for f in scene.get("frames", [])}
    scene_hits = defaultdict(list)
    usable = []
    for ref in refs:
        f = scene_rows.get(ref, {})
        parts = f.get("views", [])
        whole = next((p for p in parts if p["view"] == "whole"), None)
        if whole:
            ranked = sorted(whole["relative_scores"].values(), reverse=True)
            usable.append(
                bool(ranked)
                and (
                    ranked[0] >= scene_cfg["usable_top1_threshold"]
                    or sum(ranked[:3]) >= scene_cfg["usable_top3_mass"]
                )
            )
        else:
            usable.append(False)
        for tag in dims["scenes"]:
            if any(
                v["relative_scores"].get(tag, 0) >= scene_cfg["relative_threshold"]
                and v["cosine_scores"].get(tag, 0) >= scene_cfg["cosine_threshold"]
                for v in parts
            ):
                scene_hits[tag].append(ref)
    segmentation_rows = [f for f in segmentation.get("frames", []) if f["frameRef"] in set(refs)]
    for f in segmentation_rows:
        primary = scene_rows.get(f["frameRef"], {}).get("scores", {})
        if primary.get("indoor", 0) > 0.4:
            continue
        for label, tag in [("road", "road"), ("sidewalk", "sidewalk"), ("vegetation", "park")]:
            if f["fractions"].get(label, 0) >= 0.05:
                scene_hits[tag].append(f["frameRef"])
    scene_covered = (
        quality
        and len(usable) == len(refs)
        and sum(usable) >= 0.8 * len(refs)
        and perception["input"]["kind"] == "video_window"
    )
    for tag in dims["scenes"]:
        if scene_hits[tag]:
            out["scenes"][tag] = state(
                "present", "本地场景分类／语义区域输出命中该标签", sorted(set(scene_hits[tag]))
            )
        elif scene_covered:
            out["scenes"][tag] = missing(
                "scenes", tag, "场景分类正常完成，连续画面及多区域标签均未命中该必要场景"
            )
        else:
            out["scenes"][tag] = state("unknown", "场景分类不充分或输入是局部图像，未命中不作排除", refs)
    if out["scenes"]["school_gate"]["state"] == "present":
        out["scenes"]["campus"] = state(
            "present", "学校门口标签上卷为校园环境", out["scenes"]["school_gate"]["evidence_refs"]
        )
    if out["scenes"]["sidewalk"]["state"] == "present" and out["scenes"]["road"]["state"] != "present":
        out["scenes"]["road"] = state(
            "present", "人行道属于道路及路侧场景", out["scenes"]["sidewalk"]["evidence_refs"]
        )
    # Detected classes have explicit primary bindings. Open vocabulary classes
    # without a reviewed missing-output policy never manufacture an absence.
    object_cfg = cfg["objects_matching"]
    details = defaultdict(list)
    per_frame = defaultdict(lambda: defaultdict(list))
    for f in perception["bdd"]:
        ref = perception["input"]["id"] + ":" + str(f["sourceFrameIndex"])
        for b in f["objects"]:
            threshold = (
                object_cfg["rider_confidence"] if b["label"] == "rider" else object_cfg["bdd_confidence"]
            )
            if b["score"] < threshold:
                continue
            for tag, labels in BDD.items():
                if b["label"] in labels:
                    details[tag].append(
                        {"tool": "BDD YOLO", "frameRef": ref, "label": b["label"], "score": b["score"]}
                    )
                    per_frame[tag][(ref, "BDD")].append((b.get("track_id"), b["bbox"]))
    for f in perception["open_vocabulary"]:
        for b in f["objects"]:
            if b["score"] < object_cfg["world_confidence"]:
                continue
            tags = set([b["tag"], SUBTYPES.get(b["label"], b["tag"])])
            if b["label"] == "person riding a bicycle" and b["score"] >= object_cfg.get(
                "world_rider_confidence", 0.4
            ):
                tags.add("person")
            for tag in tags:
                details[tag].append(
                    {
                        "tool": "YOLO-World",
                        "frameRef": f["frameRef"],
                        "label": b["label"],
                        "score": b["score"],
                    }
                )
                per_frame[tag][(f["frameRef"], "World")].append((None, b["bbox"]))
    # A pose estimate cannot establish that a person exists.
    for f in ((grounding or {}) if cfg.get("quality_review", {}).get("grounding_enabled", False) else {}).get(
        "frames", []
    ):
        if f["frameRef"] not in refs:
            continue
        for b in f["objects"]:
            if b["score"] < 0.35:
                continue
            tag = b["tag"]
            details[tag].append(
                {
                    "tool": "Grounding DINO补充",
                    "frameRef": f["frameRef"],
                    "label": b["label"],
                    "score": b["score"],
                }
            )
            per_frame[tag][(f["frameRef"], "Grounding")].append((None, b["bbox"]))
    for tag, labels in SEG.items():
        for f in segmentation_rows:
            if sum(f["fractions"].get(label, 0) for label in labels) >= 0.04:
                details[tag].append(
                    {
                        "tool": segmentation.get("tool", "semantic segmentation"),
                        "frameRef": f["frameRef"],
                        "labels": labels,
                    }
                )
    for tag in dims["objects"]:
        entries = details[tag]
        max_count = max([len(v) for v in per_frame[tag].values()], default=0)
        identities = {i for v in per_frame[tag].values() for i, _ in v if i is not None}
        count = max(max_count, len(identities), 1 if entries else 0)
        extra = {
            "count_upper_bound": count,
            "max_visible_count": max_count,
            "distinct_track_count": len(identities),
            "count_covered": bool(quality and dims["objects"][tag]["missing_mode"] == "label_miss"),
            "tool_evidence": entries[:24],
        }
        if entries:
            out["objects"][tag] = state(
                "present",
                "绑定的目标检测／姿态／分割工具已命中",
                sorted(set(e["frameRef"] for e in entries)),
                **extra,
            )
        else:
            out["objects"][tag] = missing(
                "objects", tag, "该对象属于已支持检测类别；工具完成但本窗口没有命中其绑定类别", **extra
            )
    # Functional scene suggestions require independent object anchors. A road
    # image with trees is not sufficient evidence for a garbage collection site.
    anchors = {
        "waste_site": ["bin", "waste", "debris"],
        "transport_hub": ["bus_shelter"],
        "market": ["stall"],
        "waterfront": ["water"],
        "construction": ["scaffold", "debris"],
        "park": ["plant"],
        "building": ["building"],
    }
    identity_only = {
        "campus",
        "school_gate",
        "residential",
        "public_toilet",
        "railway",
        "parking_lot",
        "square",
    }
    for tag in identity_only | set(anchors):
        prior = out["scenes"][tag]
        if prior["state"] != "present":
            continue
        corroborated = tag in anchors and any(out["objects"][t]["state"] == "present" for t in anchors[tag])
        if not corroborated:
            out["scenes"][tag] = state(
                "unknown",
                "场景分类仅为假设，缺少对应对象佐证或功能身份确认；保留候选",
                prior["evidence_refs"],
                classifier_hypothesis=True,
            )
    children = [
        "utility_box",
        "light",
        "sign",
        "bin",
        "bench",
        "hydrant",
        "road_barrier",
        "traffic_sign",
        "street_light",
        "traffic_light",
        "bus_shelter",
        "telephone_booth",
        "exercise_equipment",
    ]
    if any(out["objects"][t]["state"] == "present" for t in children):
        out["objects"]["facility"] = state(
            "present", "由已命中的公共设施子类上卷", refs, count_upper_bound=1, count_covered=False
        )
    person = out["objects"]["person"]
    count = person.get("max_visible_count", 0)
    if person.get("count_covered"):
        out["objects"]["crowd"] = state(
            "present" if count >= 2 else "absent",
            "人员检测计数组合，至少两人为多人",
            refs,
            negative_coverage_validated=count < 2,
            count_covered=True,
            count_upper_bound=count,
            max_visible_count=count,
        )
    # Context-free basic behaviors and their directly bound tool labels.
    rider = any(
        b["label"] == "rider" and b["score"] >= object_cfg["rider_confidence"]
        for f in perception["bdd"]
        for b in f["objects"]
    ) or any(
        b["label"] == "person riding a bicycle" and b["score"] >= object_cfg["world_confidence"]
        for f in perception["open_vocabulary"]
        for b in f["objects"]
    )
    out["behaviors"]["riding"] = (
        state("present", "骑手类别／骑行检测命中", refs, subject_tags=["person", "two_wheeler"])
        if rider
        else missing(
            "behaviors", "riding", "骑手检测正常完成，未命中骑行类别", subject_tags=["person", "two_wheeler"]
        )
    )
    if person.get("count_covered"):
        out["behaviors"]["gathering"] = state(
            "present" if count >= 2 else "absent",
            "可见人员计数的基础多人线索；不等同于异常聚集",
            refs,
            negative_coverage_validated=count < 2,
            subject_tags=["person", "crowd"],
        )
    if out["objects"]["smoke_fire"]["state"] == "present":
        out["behaviors"]["burning"] = state("present", "烟火对象提供正向线索，仍需核验", refs)
    # Motion is bound to actor classes, so moving cars cannot prove running people.
    tracks = {t["id"]: t for t in perception["tracks"]}
    subject_states = {}
    for tag in ["person", "car", "truck", "two_wheeler"]:
        detections = [
            b
            for f in perception["bdd"]
            for b in f["objects"]
            if SUBJECT_LABEL.get(b["label"]) == tag
            and b["score"]
            >= (object_cfg["rider_confidence"] if b["label"] == "rider" else object_cfg["bdd_confidence"])
        ]
        ids = {b.get("track_id") for b in detections}
        selected = [tracks[i] for i in ids if i in tracks]
        coverage = bool(
            quality
            and detections
            and None not in ids
            and len(selected) == len(ids)
            and all(t["motion_samples"] >= 5 and t["state"] in ["moving", "stationary"] for t in selected)
        )
        subject_states[tag] = {}
        for action in ["moving", "stationary"]:
            positive = any(t["state"] == action for t in selected)
            v = (
                state("present", "相机运动补偿后的轨迹命中该状态", refs, subject_tags=[tag])
                if positive
                else state(
                    "absent",
                    "该主体的完整可用轨迹均为相反运动状态",
                    refs,
                    negative_coverage_validated=True,
                    subject_tags=[tag],
                )
                if coverage or out["objects"][tag]["state"] == "absent"
                else state("unknown", "该主体轨迹或相机运动补偿不足", refs, subject_tags=[tag])
            )
            subject_states[tag][action] = v
    for action in ["moving", "stationary"]:
        values = {t: v[action] for t, v in subject_states.items()}
        present = [v for v in values.values() if v["state"] == "present"]
        out["behaviors"][action] = state(
            "present" if present else "unknown", "按事件必要主体选择对应运动轨迹", refs, by_subject=values
        )
    # Pose/contact predicates only certify a miss when required people are covered.
    pose_frames = []
    lying_refs = []
    contact_refs = []
    pose_rows = [{**f, "people": [p for p in f["people"] if p.get("anchored")]} for f in perception["poses"]]
    for f in pose_rows:
        valid = []
        for p in f["people"]:
            k = p["keypoints"]
            if len(k) < 13 or not all(k[i][2] > 0.3 for i in [5, 6, 11, 12]):
                continue
            sx = (k[5][0] + k[6][0]) / 2
            sy = (k[5][1] + k[6][1]) / 2
            hx = (k[11][0] + k[12][0]) / 2
            hy = (k[11][1] + k[12][1]) / 2
            valid.append(p)
            if abs(sx - hx) > 1.3 * max(10, abs(sy - hy)):
                lying_refs.append(f["frameRef"])
        pose_frames.append(bool(valid))
        for i, a in enumerate(f["people"]):
            for b in f["people"][i + 1 :]:
                x = a["bbox"]
                y = b["bbox"]
                gap = math.hypot(
                    max(0, max(x[0], y[0]) - min(x[2], y[2])), max(0, max(x[1], y[1]) - min(x[3], y[3]))
                )
                if gap < 0.12 * min(x[3] - x[1], y[3] - y[1]):
                    contact_refs.append(f["frameRef"])
    pose_covered = (
        quality
        and bool(pose_frames)
        and sum(pose_frames) >= 0.8 * len(pose_frames)
        and all(len(f["people"]) >= max(1, count) for f in pose_rows)
    )
    out["behaviors"]["lying"] = (
        state("present", "肩髋躯干方向命中水平姿态", lying_refs, subject_tags=["person"])
        if lying_refs
        else missing("behaviors", "lying", "完整可用姿态未命中躺卧", subject_tags=["person"])
        if pose_covered
        else state("unknown", "躯干关键点覆盖不足", refs, subject_tags=["person"])
    )
    contact_covered = pose_covered and all(len(f["people"]) >= max(1, count) for f in perception["poses"])
    out["behaviors"]["physical_contact"] = (
        state("present", "人员框近接形成互动线索", contact_refs, subject_tags=["person"])
        if contact_refs
        else missing(
            "behaviors", "physical_contact", "可用人员姿态与空间关系未命中近接互动", subject_tags=["person"]
        )
        if contact_covered or person["state"] == "absent"
        else state("unknown", "人员姿态／人数覆盖不足", refs, subject_tags=["person"])
    )
    out["behaviors"].update(pair_behaviors(perception, quality, refs))
    out["tool_summary"] = {
        "quality_passed": bool(quality),
        "scene_output_covered": bool(scene_covered),
        "generative_screening_calls": 0,
        "rule_alignment": True,
    }
    return out


def pair_behaviors(perception, quality, refs):
    # Relative distance is normalized by target height. Direction uses ego-motion
    # compensated residual velocities, not raw image displacement.
    by_frame = {f["sourceFrameIndex"]: f for f in perception["bdd"]}
    motion = {f.get("sourceFrameIndex"): f for f in perception.get("motion", [])}
    histories = defaultdict(list)
    last = {}
    for ordinal, (index, f) in enumerate(sorted(by_frame.items())):
        m = motion.get(index, {})
        matrix = m.get("affine")
        for b in f["objects"]:
            if b["label"] not in ["person", "rider"] or b.get("track_id") is None:
                continue
            identity = b["track_id"]
            box = b["bbox"]
            center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            velocity = None
            if identity in last and last[identity][0] == ordinal - 1 and matrix and m.get("valid"):
                x, y = last[identity][1]
                velocity = (
                    center[0] - (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]),
                    center[1] - (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]),
                )
            histories[identity].append(
                {
                    "index": index,
                    "time": f["sourceSeconds"],
                    "center": center,
                    "height": max(10, box[3] - box[1]),
                    "velocity": velocity,
                }
            )
            last[identity] = (ordinal, center)
    evaluable = []
    chasing = []
    following = []
    identities = list(histories)
    for i, a in enumerate(identities):
        for b in identities[i + 1 :]:
            left = {p["index"]: p for p in histories[a]}
            right = {p["index"]: p for p in histories[b]}
            shared = sorted(set(left) & set(right))
            samples = []
            for index in shared:
                x, y = left[index], right[index]
                if x["velocity"] is None or y["velocity"] is None:
                    continue
                vx, vy = x["velocity"], y["velocity"]
                nx = math.hypot(*vx)
                ny = math.hypot(*vy)
                h = (x["height"] + y["height"]) / 2
                direction = (vx[0] * vy[0] + vx[1] * vy[1]) / max(1e-6, nx * ny)
                gap = math.dist(x["center"], y["center"]) / h
                samples.append((x["time"], gap, direction, min(nx, ny) / h))
            if len(samples) < 8 or samples[-1][0] - samples[0][0] < 2:
                continue
            evaluable.append((a, b))
            start = sum(s[1] for s in samples[:3]) / 3
            end = sum(s[1] for s in samples[-3:]) / 3
            coherent = sum(s[2] > 0.7 and s[3] > 0.015 for s in samples) >= 0.7 * len(samples)
            if coherent and start > 0.5 and end < 0.8 * start:
                chasing.append((a, b))
            if coherent and start > 0.5 and abs(end - start) < 0.2 * start:
                following.append((a, b))
    complete = (
        quality and len(histories) >= 2 and len(evaluable) == len(identities) * (len(identities) - 1) // 2
    )
    result = {}
    for action, positives in [("chasing", chasing), ("following", following)]:
        result[action] = {
            "state": "present" if positives else "absent" if complete else "unknown",
            "subject_tags": ["person"],
            "reason": "双轨迹相对距离及补偿后方向规则命中"
            if positives
            else "完整可评估的双轨迹未命中该相对运动模式"
            if complete
            else "共同轨迹时长／运动补偿不足，保留条件",
            "evidence_refs": list(refs),
            "negative_coverage_validated": bool(complete and not positives),
            "track_pairs": positives,
            "evaluated_pairs": evaluable,
        }
    return result
