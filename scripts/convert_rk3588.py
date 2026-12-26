"""Convert an exported ONNX graph using the RK3588 toolkit, on an x86 Linux PC."""

import argparse
from pathlib import Path

from rknn.api import RKNN


def check(code, stage):
    if code != 0:
        raise RuntimeError(f"{stage} failed ({code})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    model = RKNN(verbose=False)
    # Input has already been normalized on the host, keep floating point outputs.
    try:
        check(model.config(target_platform="rk3588", optimization_level=3), "config")
        check(model.load_onnx(model=str(args.graph)), "load_onnx")
        check(model.build(do_quantization=False), "build")
        check(model.export_rknn(str(args.graph.with_suffix(".rknn"))), "export")
    finally:
        model.release()
