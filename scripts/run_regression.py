"""An actual local video + six graphs. Only the loopback VLM replies are scripted."""

import argparse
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
    parser.add_argument("--backend", choices=["onnx", "rknn"], default="onnx")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("请指定全新的回归输出目录")
    calls = []
    actions = [
        ("detect_objects", {}),
        ("track_objects", {}),
        ("crop_region", {"frame": "F1", "bbox": [0.2, 0.3, 0.4, 0.5]}),
        ("enhance_contrast", {"frame": "F1"}),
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
    print("五工具回归通过，模型回复为模拟数据。")
