"""Fixed model ABI. Explicit backends: no silent CPU fallback on an NPU error."""

import ctypes as C
import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .rk1828 import model_path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("bdd", "world", "pose", "segment", "scene", "sr")


class Graph:
    def __init__(self, name, folder, backend, engine=None):
        self.spec = json.loads((folder / (name + ".json")).read_text())
        self.shape = tuple(self.spec["output_shape"])
        self.side = self.spec["size"]
        self.backend = backend
        self.name = name
        self.lock = Lock()
        self.handle = None
        self.folder = folder
        if backend == "rk1828":
            if engine is None:
                raise ValueError("需要 RK1828 推理引擎")
            self.engine = engine
            file = model_path(folder, engine.sdk, name)
            if not file.with_suffix(".weight").is_file():
                raise FileNotFoundError(file.with_suffix(".weight"))
        else:
            file = folder / (name + "." + backend)
        self.path = file
        if not file.is_file():
            raise FileNotFoundError(file)
        if backend == "onnx":
            import onnxruntime as ort

            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 4
            opt.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(file), sess_options=opt, providers=["CPUExecutionProvider"]
            )
        elif backend == "rknn":
            self.lib = C.CDLL(str(ROOT / "build/librkvision.so"))
            self.lib.open_model.argtypes = [C.c_char_p, C.c_int, C.POINTER(C.c_int), C.c_int]
            self.lib.open_model.restype = C.c_void_p
            self.lib.run_model.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
            self.lib.release_model.argtypes = [C.c_void_p]
            self.lib.release_model.restype = None
            dims = (C.c_int * len(self.shape))(*self.shape)
            self.handle = self.lib.open_model(bytes(file), self.side, dims, len(self.shape))
            if not self.handle:
                raise RuntimeError(f"{name} RKNN 加载或张量形状检查失败")
        elif backend != "rk1828":
            raise ValueError(backend)

    def __call__(self, rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.float32)
        if rgb.shape != (self.side, self.side, 3):
            raise ValueError(f"{self.name} 输入形状不匹配")
        with self.lock:
            if self.backend == "onnx":
                value = self.session.run(None, {"rgb": rgb.transpose(2, 0, 1)[None]})[0]
            elif self.backend == "rk1828":
                value = self.engine.infer(self, rgb)
            else:
                value = np.empty(self.shape, dtype=np.float32)
                code = self.lib.run_model(self.handle, rgb.ctypes.data, value.ctypes.data)
                if code:
                    raise RuntimeError(f"{self.name} NPU 推理失败 {code}")
        if value.shape != self.shape or not np.isfinite(value).all():
            raise ValueError(f"{self.name} 模型输出形状或数值异常")
        return value[0]

    def close(self):
        if self.handle:
            self.lib.release_model(self.handle)
            self.handle = None


def detect(graph, image, threshold=0.12, iou=0.6):
    h, w = image.shape[:2]
    size = graph.side
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    x, y = (size - nw) // 2, (size - nh) // 2
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh))
    pred = graph(padded[:, :, ::-1].astype(np.float32) / 255).T
    labels = graph.spec["labels"]
    scores = pred[:, 4 : 4 + len(labels)]
    if scores.min() < -0.01 or scores.max() > 1.01:
        raise ValueError("检测分数超出范围")
    ids = scores.argmax(1)
    values = scores.max(1)
    keep = np.flatnonzero(values >= threshold)
    if not len(keep):
        return []
    xywh = pred[keep, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    # Per-class NMS via separated coordinate ranges.
    shifted = xywh.copy()
    shifted[:, 0] += ids[keep] * (4 * size)
    valid = cv2.dnn.NMSBoxes(shifted.tolist(), values[keep].tolist(), threshold, iou)
    results = []
    for local in np.asarray(valid, dtype=int).ravel()[:160]:
        index = keep[local]
        a, b, c, d = xywh[local]
        box = [
            max(0, float((a - x) / scale)),
            max(0, float((b - y) / scale)),
            min(w, float((a + c - x) / scale)),
            min(h, float((b + d - y) / scale)),
        ]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        item = {
            "bbox": box,
            "label": labels[ids[index]],
            "score": float(values[index]),
            "class_id": int(ids[index]),
        }
        if graph.name == "pose":
            points = pred[index, 5:].reshape(-1, 3).copy()
            points[:, :2] = (points[:, :2] - [x, y]) / scale
            item["keypoints"] = points.tolist()
        results.append(item)
    return results


def _sr_patch(graph, image):
    # A bounded region for RealESRGAN x4. Keep the original aspect ratio.
    h, w = image.shape[:2]
    size = graph.side
    scale = min(1.0, size / max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    patch = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    patch = cv2.copyMakeBorder(patch, 0, size - nh, 0, size - nw, cv2.BORDER_REFLECT_101)
    result = graph(patch[:, :, ::-1].astype(np.float32) / 255).transpose(1, 2, 0)
    return (result[: 4 * nh, : 4 * nw, ::-1].clip(0, 1) * 255).round().astype(np.uint8)


def super_resolve(graph, image, max_input_side=128):
    """Bound memory before running fixed-size tiles. Discard overlapping context at seams."""
    h, w = image.shape[:2]
    if max(h, w) > max_input_side:
        scale = max_input_side / max(h, w)
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    if max(h, w) <= graph.side:
        return _sr_patch(graph, image)
    border = min(12, graph.side // 4)
    stride = graph.side - 2 * border
    result = np.empty((h * 4, w * 4, 3), np.uint8)
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            top, left = max(0, y - border), max(0, x - border)
            bottom, right = min(h, y + stride), min(w, x + stride)
            tile = _sr_patch(graph, image[top : bottom + border, left : right + border])
            result[y * 4 : bottom * 4, x * 4 : right * 4] = tile[
                (y - top) * 4 : (bottom - top) * 4, (x - left) * 4 : (right - left) * 4
            ]
    return result


class Mask2Former:
    """Optional original configuration on a workstation for comparison only."""

    spec = {"description": "Mask2Former Swin-L Cityscapes"}
    backend = "torch"

    def __init__(self, path):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(path, local_files_only=True).eval()

    def fractions(self, pil):
        import torch

        with torch.inference_mode():
            outputs = self.net(**self.processor(images=pil, return_tensors="pt"))
            mask = self.processor.post_process_semantic_segmentation(
                outputs, target_sizes=[(pil.height, pil.width)]
            )[0].numpy()
            return {label: float((mask == i).mean()) for i, label in self.net.config.id2label.items()}

    def close(self):
        pass
