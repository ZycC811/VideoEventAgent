"""Conditional open-source zoom for tiny mobility targets; no generative calls."""

from integrations.open_screening.quality_gate import iou

POLICY = "mobility-zoom-20261216-v2"
TAGS = {"person", "car", "truck", "two_wheeler", "plant", "pole"}


def compatible(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min(max(0, a[2] - a[0]) * max(0, a[3] - a[1]), max(0, b[2] - b[0]) * max(0, b[3] - b[1]))
    return iou(a, b) >= 0.2 or bool(smaller and overlap / smaller >= 0.6)


def search_region(anchor):
    x1, y1, x2, y2 = anchor["bbox"]
    w = x2 - x1
    h = y2 - y1
    return [x1 - 0.25 * w, max(0, y1 - 1.5 * h), x2 + 0.25 * w, y2]


def select_candidates(candidates, anchors):
    unique = []
    for a in sorted(anchors, key=lambda a: -a["score"]):
        if not any(compatible(a["bbox"], k["bbox"]) for k in unique):
            unique.append(a)
    used = set()
    accepted = []
    for raw in sorted(candidates, key=lambda b: -b["score"]):
        matches = [i for i, a in enumerate(unique) if compatible(raw["bbox"], search_region(a))]
        if not matches:
            continue
        index = max(matches, key=lambda i: iou(raw["bbox"], unique[i]["bbox"]))
        if index in used:
            continue
        used.add(index)
        b = dict(raw)
        b["mobility_anchor"] = unique[index]
        b["raw_zoom_bbox"] = b["bbox"]
        if b["label"] == "person riding a bicycle":
            a = b["mobility_anchor"]["bbox"]
            x = b["bbox"]
            b["bbox"] = [min(a[0], x[0]), min(a[1], x[1]), max(a[2], x[2]), max(a[3], x[3])]
        accepted.append(b)
    return accepted
