"""Build a single RK1828 graph and its weight file in an isolated Linux x86_64 environment."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def freeze_world(source, dest):
    """Fold the fixed vocabulary's three W @ reshape(features) into equivalent 1x1 convolutions."""
    model = onnx.load(str(source))
    g = model.graph
    by_out = {v: n for n in g.node for v in n.output}
    heads = [n for n in g.node if n.op_type == "MatMul" and "/cv4." in n.name]
    if len(heads) != 3 or len({h.input[0] for h in heads}) != 1:
        raise ValueError("期望三个固定词表分类头")
    # Extract only the text features. ONNX Runtime must be able to evaluate them without images.
    key = heads[0].input[0]

    def ancestors(outputs):
        needed = set(outputs)
        for n in reversed(g.node):
            if needed.intersection(n.output):
                needed.update(n.input)
        return needed

    needed = ancestors([key])
    if any(i.name in needed for i in g.input):
        raise ValueError("词表依赖动态输入")
    sub = helper.make_graph(
        [n for n in g.node if needed.intersection(n.output)],
        "vocabulary",
        [],
        [helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, None)],
        [p for p in g.initializer if p.name in needed],
    )
    net = helper.make_model(sub, opset_imports=model.opset_import, ir_version=model.ir_version)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    w = ort.InferenceSession(net.SerializeToString(), opt, providers=["CPUExecutionProvider"]).run(None, {})[
        0
    ]
    if w.shape != (1, 69, 512):
        raise ValueError(f"词表形状不匹配 {w.shape}")
    g.initializer.append(numpy_helper.from_array(w[0, :, :, None, None].copy(), name="fixed_vocab_kernel"))
    for head in heads:
        before = by_out[head.input[1]]
        (after,) = [n for n in g.node if head.output[0] in n.input]
        if before.op_type != "Reshape" or after.op_type != "Reshape":
            raise ValueError("分类头结构不匹配")
        after.CopyFrom(
            helper.make_node(
                "Conv",
                [before.input[0], "fixed_vocab_kernel"],
                list(after.output),
                name=head.name + "_conv",
                kernel_shape=[1, 1],
            )
        )
    needed = ancestors([g.output[0].name])
    keep = [n for n in g.node if needed.intersection(n.output)]
    del g.node[:]
    g.node.extend(keep)
    onnx.checker.check_model(model)
    onnx.save(model, str(dest))


def check(status, stage):
    if status != 0:
        raise RuntimeError(f"{stage} failed ({status})")


def sample(side):
    return np.random.default_rng(1828).random((1, 3, side, side), dtype=np.float32)


def compare(graph, shape, x, y):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    opt.inter_op_num_threads = 1
    reference = ort.InferenceSession(str(graph), opt, providers=["CPUExecutionProvider"]).run(
        None, {"rgb": x}
    )[0]
    if list(y.shape) != shape or y.shape != reference.shape or y.dtype != np.float32:
        raise ValueError("ONNX 和模拟器输出形状或类型异常")

    def cosine(a, b):
        a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
        return float(a @ b / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))

    stats = {"shape": shape, "cosine": cosine(y, reference), "mae": float(np.abs(y - reference).mean())}
    if graph.stem in ("bdd", "world", "pose"):
        # Prevent the high magnitude bounding box coordinates from hiding score errors.
        end = 5 if graph.stem == "pose" else shape[1]
        stats["score_cosine"] = cosine(y[:, 4:end], reference[:, 4:end])
    if (
        not all(np.isfinite(v) for k, v in stats.items() if k != "shape")
        or min(stats["cosine"], stats.get("score_cosine", 1)) < 0.95
    ):
        raise RuntimeError(f"simulator mismatch {stats}")
    return stats


def convert(source, sdk):
    from rknn.api import RKNN

    spec = json.loads(source.with_suffix(".json").read_text())
    shape = spec["output_shape"]
    dest = source.parent / "rk1828" / sdk
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest / (source.stem + s)).exists() for s in (".rknn", ".weight")):
        raise FileExistsError(f"请先归档 {dest}/{source.stem} 的现有模型")
    old = Path.cwd()
    with TemporaryDirectory(dir=dest) as tmp:
        try:
            os.chdir(tmp)
            graph = source
            if source.stem == "world":
                graph = Path(tmp) / "world_fixed.onnx"
                freeze_world(source, graph)
            model = RKNN(verbose=False)
            try:
                check(
                    model.config(
                        target_platform="rk1828",
                        core_num=1,
                        rknn_build_parallelism=2,
                        input_attrs={"rgb": {"dtype": "float32", "layout": "NCHW"}},
                        output_attrs={
                            "result": {
                                "dtype": "float32",
                                "layout": "NCHW" if len(shape) == 4 else "UNDEFINED",
                            }
                        },
                    ),
                    "config",
                )
                check(model.load_onnx(model=str(graph)), "load_onnx")
                check(model.build(do_quantization=False), "build")
                check(model.export_rknn(source.stem + ".rknn"), "export_rknn")
                check(model.init_runtime(), "simulator")
                x = sample(spec["size"])
                y = model.inference(inputs=[x], data_format=["nchw"])[0]
                stats = compare(source, shape, x, y)
            finally:
                model.release()
            paths = [Path(tmp) / (source.stem + suffix) for suffix in (".rknn", ".weight")]
            if not all(p.stat().st_size for p in paths):
                raise ValueError("导出的图或权重为空")
            for p in paths:
                p.rename(dest / p.name)
            return stats
        finally:
            os.chdir(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    sdk = version("rknn3-toolkit")
    if sdk not in {"1.0.0", "1.1.0"}:
        parser.error(f"未验证的工具链 {sdk}")
    print(json.dumps(convert(args.graph.resolve(strict=True), sdk)))
