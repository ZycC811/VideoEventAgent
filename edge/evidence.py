"""Read-only, task-local visual tools. All times in tool arguments are window relative."""

import base64
import math
from pathlib import Path

import cv2
import numpy as np

from integrations.stream_agent.scheduler import atomic_json

from .models import detect, super_resolve
from .tool_catalog import CATALOG, VALIDATORS, reference, tools_list
from .vision import read_frame, save_image, track_rows


def previews(values, limit):
    if len(values) <= limit:
        return values
    return [values[round(i)] for i in np.linspace(0, len(values) - 1, int(limit))]


def metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "edges": int(cv2.countNonZero(cv2.Canny(gray, 100, 200))),
    }


def region(image, box, expand):
    if box is None:
        return image, [0, 0, 1, 1]
    x, y, r, s = box
    if not (0 <= x < r <= 1 and 0 <= y < s <= 1):
        raise ValueError("无效框")
    h, w = image.shape[:2]
    dx, dy = (r - x) * (expand - 1) / 2, (s - y) * (expand - 1) / 2
    left, top = int(w * max(0, x - dx)), int(h * max(0, y - dy))
    right, bottom = math.ceil(w * min(1, r + dx)), math.ceil(h * min(1, s + dy))
    return image[top:bottom, left:right], [left / w, top / h, right / w, bottom / h]


def normalize(box, shape):
    h, w = shape[:2]
    return [v / (h if i % 2 else w) for i, v in enumerate(box)]


class Evidence:
    def __init__(self, video, task, fps, graphs, folder):
        self.video, self.graphs, self.folder = video, graphs, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.start, self.duration, self.fps = task["start"], task["end"] - task["start"], fps
        first, end = self.bounds(0, self.duration)
        self.indices = {
            f"F{i}": int(n) for i, n in enumerate(np.unique(np.linspace(first, end - 1, 6).round()), 1)
        }
        self.receipts, self.batches, self.history, self.initial = {}, {}, [], []
        self.latest = None
        self.metadata = {}
        cap = cv2.VideoCapture(str(video))
        try:
            for key, idx in self.indices.items():
                self.initial.append(self.store(key, idx, "source", read_frame(cap, idx)))
        finally:
            cap.release()

    def bounds(self, start, end):
        if not 0 <= start < end <= self.duration <= 22.001 or self.start < 0:
            raise ValueError("超出本次核验窗口")
        first = math.ceil((self.start + start) * self.fps - 1e-6)
        stop = math.ceil((self.start + end) * self.fps - 1e-6)
        if stop <= first:
            raise ValueError("时间段内无完整帧")
        return first, stop

    def samples(self, start, end, rate):
        first, stop = self.bounds(start, end)
        step = self.fps / min(self.fps, rate)
        return list(
            dict.fromkeys(
                first + round(i * step)
                for i in range(math.ceil((stop - first) / step))
                if first + round(i * step) < stop
            )
        )

    def store(self, ref, idx, tool, image, **details):
        key = next((k for k, n in self.indices.items() if idx == n), None)
        path = self.folder / (ref + ".jpg")
        item = dict(
            ref=ref,
            sourceFrame=key,
            sourceFrameIndex=idx,
            sourceSeconds=round(idx / self.fps, 5),
            windowSeconds=round(idx / self.fps - self.start, 5),
            tool=tool,
            path=path.name,
            sha256=save_image(path, image),
            **details,
        )
        self.receipts[ref] = item
        atomic_json(self.folder / "evidence-index.json", self.receipts)
        return item

    def source(self, raw, idx):
        for key, n in self.indices.items():
            if n == idx:
                return self.receipts[key]
        key = f"F{len(self.indices) + 1}"
        self.indices[key] = idx
        return self.store(key, idx, "source", raw)

    def output(self, idx, tool, image, **details):
        return self.store(f"E{len(self.receipts) + 1}", idx, tool, image, **details)

    def batch(self, args):
        did = args.get("detection_id", self.latest)
        if did not in self.batches:
            raise ValueError("请先执行检测并引用本任务已有的 detection_id")
        return self.batches[did]

    def detection(self, cap, args):
        did = args.get("detection_id")
        if did is None:
            num = len(self.batches) + 1
            while f"D{num}" in self.batches:
                num += 1
            did = f"D{num}"
        if did.endswith("\n") or did in self.batches:
            raise ValueError("检测批次已存在，请复用或换一个 detection_id")
        start, end = args.get("start", 0), args.get("end", self.duration)
        rate = args["fps"]
        if args.get("annotate_fps", 0) > rate:
            raise ValueError("annotate_fps 不能超过 fps")
        samples = self.samples(start, end, rate)
        first, stop = self.bounds(start, end)
        anchors = [i["sourceFrameIndex"] for i in self.initial if first <= i["sourceFrameIndex"] < stop]
        rows = {}
        for n in sorted(set(samples) | set(anchors)):
            frame = read_frame(cap, n)
            objects = detect(self.graphs["bdd"], frame, threshold=args["conf"])
            if "classes" in args:
                objects = [b for b in objects if b["label"] in args["classes"]]
            rows[n] = {"objects": objects, "shape": frame.shape[:2]}
        if "annotate_fps" in args:
            targets = self.samples(start, end, args["annotate_fps"])
            candidates = list(dict.fromkeys(min(samples, key=lambda n: abs(n - t)) for t in targets))
        else:
            candidates = anchors if anchors and args["max_annotated"] == 6 else list(rows)
        if not args["include_empty_previews"]:
            pool = candidates if "annotate_fps" in args else rows
            candidates = [n for n in pool if rows[n]["objects"]]
        selected = previews(candidates, args["max_annotated"])
        batch = dict(
            detection_id=did,
            rows=rows,
            selected=selected,
            start=start,
            end=end,
            fps=min(rate, self.fps),
            tracked=False,
        )
        self.batches[did] = batch
        self.latest = did
        return batch

    def annotate(self, cap, name, args):
        track = name == "track_objects"
        batch = self.batch(args) if track else self.detection(cap, args)
        did, rows = batch["detection_id"], batch["rows"]
        self.metadata = dict(
            detection_id=did,
            frames_scanned=len(rows),
            object_count=sum(len(r["objects"]) for r in rows.values()),
        )
        if track:
            if not batch["tracked"]:
                track_rows(rows.values(), frame_rate=max(1, round(batch["fps"])))
                batch["tracked"] = True
            summary = {}
            for n, row in rows.items():
                for b in row["objects"]:
                    tid = b["track_id"]
                    if tid is None:
                        continue
                    at = round(n / self.fps - self.start, 5)
                    t = summary.setdefault(
                        tid, dict(track_id=tid, label=b["label"], first=at, count=0, max_area=0)
                    )
                    x, y, r, s = b["bbox"]
                    t.update(
                        last=at, count=t["count"] + 1, max_area=max(t["max_area"], round((r - x) * (s - y)))
                    )
            self.metadata["tracks"] = list(summary.values())
        atomic_json(self.folder / f"{name}-{did}.json", dict(**self.metadata, rows=rows))
        images = []
        for n in batch["selected"]:
            frame = read_frame(cap, n)
            self.source(frame, n)
            objects = rows[n]["objects"]
            shown = []
            for b in objects[:32]:
                x, y, r, s = map(int, b["bbox"])
                caption = b["label"]
                if b.get("track_id") is not None:
                    caption += "#" + str(b["track_id"])
                cv2.rectangle(frame, (x, y), (r, s), (20, 240, 40), 2)
                cv2.putText(
                    frame, caption, (x, max(y - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 235, 255), 1
                )
                shown.append(
                    [caption, [round(v, 4) for v in normalize(b["bbox"], frame.shape)], round(b["score"], 4)]
                )
            images.append(
                self.output(n, name, frame, detection_id=did, objects=shown, object_count=len(objects))
            )
        return images

    def select_regions(self, name, args):
        mode = args.get("mode", "track" if "track_id" in args else "bbox" if "bbox" in args else "full")
        if mode == "full" and args.get("expand", 1) != 1:
            raise ValueError("整帧不能扩大区域")
        batch = self.batch(args) if "detection_id" in args or mode == "track" else None
        start, end = (batch["start"], batch["end"]) if batch else (0, self.duration)
        if "start" in args:
            if not start <= args["start"] < args["end"] <= end:
                raise ValueError("超出当前检测批次或窗口范围")
            start, end = args["start"], args["end"]
        first, stop = self.bounds(start, end)
        single = None
        if "frame" in args:
            single = self.indices.get(args["frame"])
            if single is None or not first <= single < stop:
                raise ValueError("帧号越界")
        elif "time" in args or (name == "super_resolve" and mode != "track"):
            t = args.get("time", (start + end) / 2)
            if not start <= t < end:
                raise ValueError("time 超出所选时间段")
            single = max(first, min(stop - 1, round((self.start + t) * self.fps)))
        if batch:
            self.metadata["detection_id"] = batch["detection_id"]
        if mode == "track":
            if not batch["tracked"]:
                raise ValueError("需先跟踪当前检测批次")
            choices = []
            for n, row in batch["rows"].items():
                if not first <= n < stop or (single is not None and single != n):
                    continue
                for obj in row["objects"]:
                    if obj["track_id"] == args["track_id"]:
                        choices.append((n, normalize(obj["bbox"], row["shape"])))
            if not choices:
                raise ValueError("所选帧没有该轨迹")
            if name == "super_resolve":
                return sorted(choices, key=lambda x: -(x[1][2] - x[1][0]) * (x[1][3] - x[1][1]))[:2]
            return previews(choices, args["max_frames"])
        if single is not None:
            return [(single, args.get("bbox"))]
        indices = previews(self.samples(start, end, args["fps"]), args["max_frames"])
        return [(n, args.get("bbox")) for n in indices]

    def transform(self, cap, name, args):
        images = []
        for n, box in self.select_regions(name, args):
            raw = read_frame(cap, n)
            image, actual = region(raw, box, args["expand"])
            details = {"bbox": actual}
            if "track_id" in args:
                details["track_id"] = args["track_id"]
            if name == "enhance_contrast":
                before = metrics(image)
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                grid = int(args["tile_grid"])
                lab[:, :, 0] = cv2.createCLAHE(clipLimit=args["clip_limit"], tileGridSize=(grid, grid)).apply(
                    lab[:, :, 0]
                )
                image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                details.update(before=before, after=metrics(image))
                scale = args["max_side"] / max(image.shape[:2])
                if scale < 1:
                    h, w = image.shape[:2]
                    image = cv2.resize(
                        image,
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
            if name == "super_resolve":
                graph = self.graphs["sr"]
                backend = "cpu" if getattr(graph, "backend", "onnx") == "onnx" else "rknn"
                if args["device"] not in ("auto", backend):
                    raise ValueError("device 与已加载后端不一致，请通过 --cpu sr 或 --backend 选择")
                image = super_resolve(graph, image, int(args["max_input_side"]))
                details.update(
                    input_size=[image.shape[1] // 4, image.shape[0] // 4],
                    device=backend,
                    backend=getattr(graph, "backend", "onnx"),
                )
            self.source(raw, n)
            images.append(self.output(n, name, image, **details))
        return images

    def run(self, name, args):
        if not isinstance(name, str) or name not in CATALOG:
            raise ValueError("工具不在允许列表")
        VALIDATORS[name].validate(args)
        if any(
            isinstance(x, float) and not math.isfinite(x) for x in [*args.values(), *args.get("bbox", [])]
        ):
            raise ValueError("工具参数必须是有限数值")
        props = CATALOG[name]["inputSchema"]["properties"]
        effective = {k: p["default"] for k, p in props.items() if "default" in p}
        effective.update(args)
        self.metadata = {}
        cap = cv2.VideoCapture(str(self.video))
        try:
            if name in ("detect_objects", "track_objects"):
                return self.annotate(cap, name, effective)
            return self.transform(cap, name, effective)
        finally:
            cap.release()

    def rpc(self, method, params=None):
        if method == "tools/list":
            return tools_list()
        if method != "tools/call" or not isinstance(params, dict) or set(params) != {"name", "arguments"}:
            raise ValueError("无效工具调用")
        images = self.call(params["name"], params["arguments"])
        content = [
            {
                "type": "image",
                "mimeType": "image/jpeg",
                "data": base64.b64encode((self.folder / i["path"]).read_bytes()).decode(),
            }
            for i in images
        ]
        return {
            "isError": False,
            "structuredContent": {
                "frames": images,
                "tool_ref": reference(CATALOG[params["name"]]),
                **self.metadata,
            },
            "content": content,
        }

    def call(self, name, args):
        images = self.run(name, args)
        self.history.append(
            {
                "tool": name,
                "tool_ref": reference(CATALOG[name]),
                "arguments": args,
                "refs": [i["ref"] for i in images],
                **self.metadata,
            }
        )
        atomic_json(self.folder / "tools.json", self.history)
        return images
