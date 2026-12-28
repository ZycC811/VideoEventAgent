"""Run the bounded offline video pipeline from the checkout root."""

import argparse
import fcntl
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from integrations.open_screening.rule_matching import route
from integrations.stream_agent.core import load_cards, windows
from integrations.stream_agent.scheduler import WindowPipeline, atomic_json

from . import rk1828
from .models import NAMES, ROOT, Graph, Mask2Former
from .qwen import Qwen, compact, trigger
from .tool_catalog import VISION, screening_bindings, tools_list
from .verify import verify
from .vision import perceive, save_image, trigger_frames


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_identity(args):
    result = {}
    engine_hashes = {}
    if args.backend == "rk1828":
        sdk = args.rk1828_sdk
        checksums = {
            path: digest
            for digest, path in (
                line.split() for line in (ROOT / "config/rk1828.sha256").read_text().splitlines()
            )
        }
    for name in NAMES:
        if name == "segment" and args.mask2former:
            result[name] = {
                "backend": "torch",
                "files": {
                    f: sha(args.mask2former / f)
                    for f in ("model.safetensors", "config.json", "preprocessor_config.json")
                },
            }
            continue
        backend = "onnx" if name in args.cpu else "rknn" if name in args.rk3588 else args.backend
        if backend == "rk1828":
            graph = rk1828.model_path(args.models, sdk, name)
            files = {}
            for key, path in (("graph", graph), ("weight", graph.with_suffix(".weight"))):
                digest = sha(path)
                if checksums.get(f"models/rk1828/{sdk}/{path.name}") != digest:
                    raise ValueError(f"RK1828 文件校验失败 {path}")
                files[key] = digest
            if not engine_hashes:
                engine_hashes = {"bridge": sha(rk1828.BRIDGE), "runtime": sha(rk1828.RUNTIMES[sdk])}
            result[name] = {
                "backend": backend,
                "sdk": sdk,
                **files,
                **engine_hashes,
                "meta": sha(args.models / (name + ".json")),
            }
            continue
        result[name] = {
            "backend": backend,
            "graph": sha(args.models / (name + "." + backend)),
            "meta": sha(args.models / (name + ".json")),
        }
    return result


def local_probe(client, folder):
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for name, bgr in [("a", (0, 0, 255)), ("b", (255, 0, 0))]:
        path = folder / (name + ".jpg")
        save_image(path, np.full((384, 384, 3), bgr, np.uint8))
        files.append(path)
    for thinking in [False, True]:
        for n in (2, 6):
            order = (files if not thinking else files[::-1]) * (n // 2)
            colors = ["red" if p == files[0] else "blue" for p in order]
            prompt = "请按图片顺序判断每张图的主色，使用英文小写颜色词。只返回一个JSON对象，键为colors，值为依次对应的字符串数组。"
            result = client.ask(prompt, order, thinking, folder / f"probe-{thinking}-{n}.json")
            if result.get("colors") != colors:
                raise RuntimeError(f"多图输入校验失败，检查模型与图片顺序 {result}")
    print("本地 Qwen 多图顺序与两组请求均通过。")


def run_video(args, graphs, client, manifest):
    cards = load_cards(args.catalog)["cards"]
    lookup = {c["reference"]["id"]: c for c in cards}
    folder = args.out
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not math.isfinite(fps) or fps <= 0 or total <= 0:
        raise ValueError("视频无法解码或帧率无效")
    duration = min(total / fps, args.seconds) if args.seconds else total / fps
    if duration <= 0:
        raise ValueError("时长必须为正")
    plan = {
        "source": sha(args.video),
        "fps": fps,
        "duration": duration,
        "catalog": sha(args.catalog),
        "vocabulary": sha(ROOT / "config/world-vocabulary.json"),
        "capabilities": sha(ROOT / "integrations/stream_agent/tool_capabilities.json"),
        "tools": [t["reference"] for t in tools_list()["tools"]],
        "vision_tools": sha(ROOT / "config/vision_tools.json"),
        "domain": args.domain,
        "screen_only": args.screen_only,
        "conservative": args.conservative,
        "batch_size": args.batch_size,
        "dense_trigger": args.dense_trigger,
        "models": manifest,
        "merge": not args.no_merge,
        "port": args.port,
        "implementation": {
            str(f.relative_to(ROOT)): sha(f)
            for part in ["edge", "integrations"]
            for f in (ROOT / part).rglob("*.py")
        },
    }
    path = folder / "plan.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["identity"] != plan:
            raise ValueError("输入、代码或配置不同，请使用新的 --out")
        schedule = saved["schedule"]
    else:
        if any(p.name != "run.lock" for p in folder.iterdir()):
            raise ValueError("新任务须使用空目录")
        schedule = list(windows(duration))
        if not schedule:
            raise ValueError("视频过短")
        if len(schedule) > 1 and not args.no_merge:
            probe = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-nostdin",
                    "-t",
                    str(duration),
                    "-i",
                    str(args.video),
                    "-an",
                    "-vf",
                    "select='gt(scene,0.35)',showinfo",
                    "-vsync",
                    "vfr",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                check=True,
                text=True,
            )
            cuts = sorted(set(float(s) for s in re.findall(r"pts_time:([0-9.]+)", probe.stderr)))
            for i, w in enumerate(schedule):
                crosses = any(w["start"] < c < w["end"] for c in cuts)
                w["scene_id"] = 1000000 + i if crosses else sum(c <= w["start"] for c in cuts)
        atomic_json(path, {"identity": plan, "schedule": schedule})
        atomic_json(
            folder / "tool-catalog.json",
            {**tools_list(), "vision": VISION, "screening": screening_bindings(bool(args.mask2former))},
        )

    def discover(window):
        start = time.monotonic()
        out = folder / "windows" / window["id"]
        out.mkdir(parents=True, exist_ok=True)
        obs, frames = perceive(args.video, window, fps, graphs, out, use_negative=not args.conservative)
        report, selected = route(cards, args.domain, obs, max_cards=args.batch_size)
        report.update(generative_screening_calls=0, window_ref=window["id"], conservative=args.conservative)
        atomic_json(out / "screening.json", report)
        candidates = []
        facts = []
        if not args.screen_only:
            if args.dense_trigger:
                frames = trigger_frames(args.video, window, fps, out)
            for batch in report["discovery_batches"]:
                refs = batch["card_refs"]
                local = out / f"batch-{batch['index']}"
                try:
                    record = trigger(client, window, frames, out, [lookup[r["id"]] for r in refs], local)
                except Exception as exc:
                    batch.update(status="needs_revisit", error=str(exc)[:350])
                    atomic_json(out / "screening.json", report)
                    raise
                facts.extend(record["observations"])
                candidates.extend(record["candidates"])
                batch["status"] = "completed"
                report["pending_card_count"] -= len(refs)
                atomic_json(out / "screening.json", report)
        record = {
            "status": "screened" if args.screen_only else "completed",
            "window": window,
            "frames": frames,
            "retained": len(selected),
            "observations": facts,
            "candidates": candidates,
            "seconds": round(time.monotonic() - start, 3),
        }
        print(
            compact(
                {
                    "start": window["start"],
                    "retained": len(selected),
                    "triggers": len(candidates),
                    "seconds": record["seconds"],
                }
            ),
            flush=True,
        )
        return record

    def verify_job(task):
        folder_job = folder / "jobs" / task["id"]
        return verify(client, args.video, task, fps, graphs, folder_job, lookup[task["event_ref"]["id"]])

    pipeline = WindowPipeline(
        folder,
        cards,
        verify_job,
        max_verifications=len(cards) * len(schedule),
        merge_pending=not args.no_merge,
    )
    jobs = pipeline.run(schedule, discover)
    states = Counter(job["status"] for job in jobs)
    summary = {
        "mode": "screen_only" if args.screen_only else "full",
        "windows": len(pipeline.records),
        "triggers": sum(len(r["candidates"]) for r in pipeline.records),
        "jobs": len(jobs),
        "states": dict(states),
    }
    print(compact(summary))
    atomic_json(folder / "summary.json", summary)
    return 1 if states["error"] else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "probe", "check-models"])
    parser.add_argument("--video", type=Path)
    parser.add_argument("--domain", choices=["公安", "城管"])
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--catalog", type=Path, default=ROOT / "integrations/stream_agent/screening_catalog.json"
    )
    parser.add_argument("--mask2former", type=Path)
    parser.add_argument(
        "--backend", choices=["rknn", "onnx", "rk1828"], default="rknn", help="rknn 使用 RK3588"
    )
    parser.add_argument("--rk1828-sdk", choices=rk1828.RUNTIMES, default="1.0.0")
    parser.add_argument(
        "--rk3588", nargs="+", choices=NAMES, default=[], help="将部分 RK1828 工具分配给 RK3588"
    )
    parser.add_argument("--cpu", nargs="+", choices=NAMES, default=[])
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--conservative", action="store_true", help="保留未检出的必要条件，关闭视觉排除")
    parser.add_argument("--dense-trigger", action="store_true", help="按原有约每秒两帧触发，需确认上下文容量")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rk3588 and args.backend != "rk1828":
        parser.error("--rk3588 仅与 --backend rk1828 配合")
    if set(args.cpu) & set(args.rk3588):
        parser.error("同一模型不能同时指定 --cpu 与 --rk3588")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("时长必须为正")
    if not 1 <= args.batch_size <= 30:
        parser.error("每批 1 到 30 张卡")
    if args.command == "run" and (not args.video or not args.domain):
        parser.error("run 要求 --video 和 --domain")
    cv2.setNumThreads(2)
    client = Qwen(args.port)
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((args.out / "run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "probe":
            local_probe(client, args.out)
            return 0
        identity = model_identity(args)
        engine = None
        if any(info["backend"] == "rk1828" for info in identity.values()):
            engine = rk1828.RK1828(args.rk1828_sdk)
            stack.callback(engine.close)
        graphs = {}
        for name, info in identity.items():
            g = (
                Mask2Former(args.mask2former)
                if info["backend"] == "torch"
                else Graph(name, args.models, info["backend"], engine)
            )
            graphs[name] = g
            stack.callback(g.close)
        if args.command == "check-models":
            check_models(graphs, args.out, identity)
            return 0
        return run_video(args, graphs, client, identity)


def check_models(graphs, folder, identity):
    report = {}
    for name, g in graphs.items():
        if g.backend == "torch":
            raise ValueError("自检仅针对导出模型")
        rgb = np.random.default_rng(3588).random((g.side, g.side, 3), dtype=np.float32)
        start = time.monotonic()
        y = g(rgb)
        if not np.any(y):
            raise RuntimeError(f"{name} 输出全零")
        report[name] = {
            **identity[name],
            "seconds": time.monotonic() - start,
            "shape": list(y.shape),
            "min": float(y.min()),
            "max": float(y.max()),
        }
        if g.backend == "rk1828" or (g.backend == "rknn" and g.path.with_suffix(".onnx").exists()):
            ref = Graph(name, g.folder, "onnx")(rgb)
            scores = (
                slice(4, 5) if name == "pose" else slice(4, None) if name in ("bdd", "world") else slice(None)
            )
            a, b = y[scores].flatten(), ref[scores].flatten()
            cosine = float(a @ b / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))
            report[name].update(cosine=cosine, max_diff=float(np.abs(a - b).max()))
        print(name, compact(report[name]), flush=True)
        atomic_json(folder / "checks.json", report)
    suspect = [k for k, v in report.items() if v.get("cosine", 1) < 0.95]
    if suspect:
        raise RuntimeError("与 CPU 数值差异较大，请检查 " + str(suspect))


if __name__ == "__main__":
    sys.exit(main())
