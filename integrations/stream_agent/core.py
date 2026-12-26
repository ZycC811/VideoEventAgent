"""Pure discovery contracts, causal windows and tentative candidate grouping."""

import json
from pathlib import Path
from uuid import uuid4

from jsonschema import validate

from integrations.open_screening.capabilities import digest
from integrations.video_window_policy import MAX_PROCESSING_SECONDS, MAX_SOURCE_WINDOWS


def load_cards(path=None):
    path = Path(path) if path else Path(__file__).with_name("screening_catalog.json")
    registry = json.loads(path.read_text(encoding="utf-8"))
    if not registry.get("cards"):
        raise ValueError("事件卡库为空")
    if "reference" in registry:
        contents = {k: v for k, v in registry.items() if k != "reference"}
        if digest(contents) != registry["reference"]["contentHash"]:
            raise ValueError("事件卡库摘要不一致")
    ids = [c["reference"]["id"] for c in registry["cards"]]
    if len(ids) != len(set(ids)):
        raise ValueError("事件卡稳定ID重复")
    for card in registry["cards"]:
        if card["reference"]["contentHash"] != digest(card["content"]):
            raise ValueError("事件卡内容摘要不一致")
    return registry


def windows(duration, boundaries=(), width=12, stride=10):
    if duration <= 0 or not 0 < stride <= width <= MAX_PROCESSING_SECONDS:
        raise ValueError("无效滑窗设置")
    cuts = sorted({0.0, float(duration), *(float(t) for t in boundaries if 0 < t < duration)})
    for scene, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        start = begin
        while start < end - 0.01:
            stop = min(start + width, end)
            yield {
                "id": uuid4().hex,
                "scene_id": scene,
                "start": round(start, 3),
                "end": round(stop, 3),
                "available_at": round(stop, 3),
            }
            if stop >= end - 0.01:
                break
            start += stride


def parse_discovery(text, window, frame_refs, cards):
    if isinstance(text, list):
        text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    region = {
        "bbox": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "subject": {"type": "string", "minLength": 1},
        "frame_refs": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"enum": list(frame_refs)},
        },
    }
    schema = {
        "type": "object",
        "required": ["observations", "primitives", "candidates"],
        "additionalProperties": False,
        "properties": {
            "observations": {"type": "array", "items": {"type": "string"}},
            "primitives": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "subject", "bbox", "frame_refs"],
                    "properties": {
                        **region,
                        "kind": {
                            "enum": [
                                "riding_person",
                                "parked_vehicle",
                                "person_contact",
                                "pavement_irregularity",
                            ]
                        },
                    },
                },
            },
            "candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["event_id", "reason", "subject", "bbox", "frame_refs", "strength"],
                    "properties": {
                        "event_id": {"enum": [c["reference"]["id"] for c in cards]},
                        "reason": {"type": "string", "minLength": 1},
                        "subject": {"type": "string", "minLength": 1},
                        "bbox": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 4,
                            "items": {"type": "number", "minimum": 0, "maximum": 1},
                        },
                        "frame_refs": {
                            "type": "array",
                            "minItems": 1,
                            "uniqueItems": True,
                            "items": {"enum": list(frame_refs)},
                        },
                        "strength": {"enum": ["suggestive", "needs_closer_look"]},
                    },
                },
            },
        },
    }
    validate(result, schema)
    by_id = {c["reference"]["id"]: c for c in cards}
    for primitive in result["primitives"]:
        x1, y1, x2, y2 = primitive["bbox"]
        if x1 >= x2 or y1 >= y2:
            raise ValueError("原语区域坐标无效")
        for card in cards:
            if primitive["kind"] != card["content"].get("activation_primitive"):
                continue
            if any(
                c["event_id"] == card["reference"]["id"] and iou(c["bbox"], primitive["bbox"]) > 0.7
                for c in result["candidates"]
            ):
                continue
            result["candidates"].append(
                {
                    "event_id": card["reference"]["id"],
                    "reason": "可见原语 " + primitive["kind"] + " 触发进一步核查；不代表异常成立",
                    "subject": primitive["subject"],
                    "bbox": primitive["bbox"],
                    "frame_refs": primitive["frame_refs"],
                    "strength": "needs_closer_look",
                    "origin": "primitive_activation",
                }
            )
    for candidate in result["candidates"]:
        x1, y1, x2, y2 = candidate["bbox"]
        if x1 >= x2 or y1 >= y2:
            raise ValueError("候选区域坐标无效")
        candidate.update(
            id=uuid4().hex,
            window_ref=window["id"],
            scene_id=window["scene_id"],
            start=window["start"],
            end=window["end"],
            available_at=window["available_at"],
            event_ref=by_id[candidate["event_id"]]["reference"],
        )
        candidate.setdefault("origin", "model_semantic_recall")
    return result


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0


def group_candidates(candidates):
    """Deduplicate review regions, never assert cross-window physical identity."""
    groups = []
    for candidate in candidates:
        window_ref = candidate.get(
            "window_ref", f"{candidate['scene_id']}:{candidate['start']}:{candidate['end']}"
        )
        matches = [
            g
            for g in groups
            if g["event_ref"] == candidate["event_ref"]
            and g["scene_id"] == candidate["scene_id"]
            and candidate["start"] <= g["end"]
            and candidate["end"] >= g["start"]
            and max(g["end"], candidate["end"]) - min(g["start"], candidate["start"])
            <= MAX_PROCESSING_SECONDS
            and len(set(g["source_window_refs"]) | {window_ref}) <= MAX_SOURCE_WINDOWS
            and iou(g["bbox"], candidate["bbox"]) >= 0.45
        ]
        if matches:
            group = matches[-1]
            group["candidate_refs"].append(candidate["id"])
            group["source_window_refs"] = list(dict.fromkeys([*group["source_window_refs"], window_ref]))
            group["end"] = max(group["end"], candidate["end"])
            group["available_at"] = max(group["available_at"], candidate["available_at"])
        else:
            groups.append(
                {
                    "id": uuid4().hex,
                    "event_ref": candidate["event_ref"],
                    "scene_id": candidate["scene_id"],
                    "start": candidate["start"],
                    "end": candidate["end"],
                    "available_at": candidate["available_at"],
                    "bbox": candidate["bbox"],
                    "candidate_refs": [candidate["id"]],
                    "source_window_refs": [window_ref],
                    "association_state": "tentative_review_region",
                    "physical_identity_confirmed": False,
                    "status": "queued",
                }
            )
    return groups


def ordered_jobs(groups, cards):
    priority = {c["reference"]["id"]: c["content"]["priority"] for c in cards}
    return sorted(
        groups, key=lambda g: (priority[g["event_ref"]["id"]] or "未分级", g["available_at"], g["id"])
    )


def batch_review_groups(groups):
    """One full-window verifier may review several distinct subjects without merging identities."""
    tasks = []
    for group in groups:
        matches = [
            t
            for t in tasks
            if t["event_ref"] == group["event_ref"]
            and t["scene_id"] == group["scene_id"]
            and group["start"] <= t["end"]
            and group["end"] >= t["start"]
            and max(t["end"], group["end"]) - min(t["start"], group["start"]) <= MAX_PROCESSING_SECONDS
            and len(set(t["source_window_refs"]) | set(group["source_window_refs"])) <= MAX_SOURCE_WINDOWS
        ]
        if matches:
            task = matches[-1]
            task["review_group_refs"].append(group["id"])
            task["candidate_refs"].extend(group["candidate_refs"])
            task["source_window_refs"] = list(
                dict.fromkeys([*task["source_window_refs"], *group["source_window_refs"]])
            )
            task["start"], task["end"] = min(task["start"], group["start"]), max(task["end"], group["end"])
            task["available_at"] = max(task["available_at"], group["available_at"])
        else:
            tasks.append(
                {
                    **group,
                    "id": uuid4().hex,
                    "candidate_refs": list(group["candidate_refs"]),
                    "review_group_refs": [group["id"]],
                    "batch_kind": "same-card full-window review",
                }
            )
    return tasks
