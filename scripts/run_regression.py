"""An actual local video + six graphs. Only the loopback VLM replies are scripted."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.__main__ import main
from tests.mock_qwen import endpoint

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["onnx", "rknn", "rk1828"], default="onnx")
    parser.add_argument("--rk1828-sdk", choices=["1.0.0", "1.1.0"], default="1.0.0")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("请指定全新的回归输出目录")
    calls = []
    actions = [
        ("detect_objects", {"classes": ["person", "rider", "car"], "detection_id": "D1", "conf": 0.22}),
        ("track_objects", {"detection_id": "D1"}),
        ("crop_region", {"time": 0.25, "expand": 1.2, "bbox": [0.2, 0.3, 0.4, 0.5]}),
        ("enhance_contrast", {"frame": "F1", "clip_limit": 2.5, "tile_grid": 6}),
        ("super_resolve", {"frame": "F1", "bbox": [0.2, 0.3, 0.4, 0.5]}),
    ]

    def respond(thinking, text, imgs):
        if not thinking:
            primitives = []
            if "未戴头盔" in text:
                primitives = [
                    {
                        "kind": "riding_person",
                        "subject": "测试",
                        "bbox": [0.2, 0.3, 0.6, 0.9],
                        "frame_refs": ["F1"],
                    }
                ]
            return {"observations": [], "primitives": primitives, "candidates": []}
        if len(calls) >= len(actions):
            return {
                "state": "uncertain",
                "reason": "模拟回复，不作业务结论",
                "evidence": ["F1"],
                "uncertainties": ["test"],
            }
        name, params = actions[len(calls)]
        calls.append(name)
        return {"tool": name, "arguments": params}

    with endpoint(respond) as server:
        sys.argv = [
            "edge",
            "run",
            "--backend",
            args.backend,
            "--rk1828-sdk",
            args.rk1828_sdk,
            "--domain",
            "公安",
            "--video",
            str(args.video),
            "--conservative",
            "--out",
            str(args.out),
            "--seconds",
            "12",
            "--port",
            str(server.port),
        ]
        if main() != 0 or len(calls) != 5 or main() != 0:
            raise SystemExit("端到端回归失败")
    jobs = list((args.out / "jobs").glob("*/tools.json"))
    if len(jobs) != 1:
        raise SystemExit("缺少实际工具调用记录")
    receipts = json.loads(jobs[0].read_text())
    if [(r["tool"], r["arguments"]) for r in receipts] != actions or not all(r["shown"] for r in receipts):
        raise SystemExit("工具请求与实际执行回执不匹配")
    print("五工具回归通过，模型回复为模拟数据。")
