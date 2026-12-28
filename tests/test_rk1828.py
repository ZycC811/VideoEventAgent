"""Exercise the real bridge on Linux with a small fake API. No NPU is required."""

import ctypes
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from edge import __main__, rk1828
from edge.models import NAMES, ROOT, Graph


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    if not shutil.which("g++") or not (ROOT / "vendor/rknn3_api.h").is_file():
        pytest.skip("requires g++ and scripts/fetch_sdk.py --header-only")
    tmp = tmp_path_factory.mktemp("bridge")
    paths = [tmp / "bridge.so", tmp / "stub.so"]
    for source, target in zip(("native/rk1828.cpp", "tests/rk1828_stub.cpp"), paths):
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Ivendor",
                source,
                "-ldl",
                "-o",
                target,
            ],
            cwd=ROOT,
            check=True,
        )
    return paths


@pytest.mark.parametrize("sdk", ["1.0.0", "1.1.0"])
def test_bridge(libraries, tmp_path, monkeypatch, sdk):
    bridge, stub = libraries
    monkeypatch.setattr(rk1828, "BRIDGE", bridge)
    monkeypatch.setitem(rk1828.RUNTIMES, sdk, stub)
    monkeypatch.setenv("TEST_SDK", sdk)
    counter = ctypes.CDLL(str(stub))
    loads = counter.test_loads()
    engine = rk1828.RK1828(sdk)
    try:
        graphs = []
        for name in ("segment", "sr"):
            graph = rk1828.model_path(tmp_path, sdk, name)
            graph.parent.mkdir(parents=True, exist_ok=True)
            graph.touch()
            (tmp_path / (name + ".json")).write_text(json.dumps({"size": 2, "output_shape": [1, 3, 2, 2]}))
            with pytest.raises(FileNotFoundError, match="weight"):
                Graph(name, tmp_path, "rk1828", engine)
            graph.with_suffix(".weight").touch()
            graphs.append(Graph(name, tmp_path, "rk1828", engine))
        rgb = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        for i in (0, 0, 1, 0):
            np.testing.assert_array_equal(graphs[i](rgb), rgb.transpose(2, 0, 1))
            assert counter.test_live() == 3
        assert counter.test_loads() == loads + 3
        monkeypatch.setenv("BAD_STRIDE", "1")
        with pytest.raises(RuntimeError, match="stride"):
            graphs[1](rgb)
        assert counter.test_live() == 0
        monkeypatch.delenv("BAD_STRIDE")
        monkeypatch.setenv("BAD_RUN", "1")
        with pytest.raises(RuntimeError, match="-18"):
            graphs[0](rgb)
        monkeypatch.delenv("BAD_RUN")
        monkeypatch.setenv("TEST_SDK", "1.2.0")
        with pytest.raises(RuntimeError, match="version"):
            graphs[0](rgb)
        assert counter.test_live() == 0
    finally:
        engine.close()
        engine.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        graphs[0](rgb)


def test_mixed_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(__main__, "ROOT", tmp_path)
    monkeypatch.setattr(rk1828, "BRIDGE", tmp_path / "bridge")
    monkeypatch.setitem(rk1828.RUNTIMES, "1.0.0", tmp_path / "runtime")
    rk1828.BRIDGE.touch()
    rk1828.RUNTIMES["1.0.0"].touch()
    args = SimpleNamespace(
        backend="rk1828",
        models=tmp_path / "models",
        cpu=["pose"],
        rk3588=["scene"],
        mask2former=None,
        rk1828_sdk="1.0.0",
    )
    files = []
    for name in NAMES:
        p = rk1828.model_path(args.models, args.rk1828_sdk, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        for f in (p, p.with_suffix(".weight")):
            f.write_bytes(b"verified")
            files.append(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(tmp_path)))
        (args.models / (name + ".json")).touch()
    (args.models / "pose.onnx").touch()
    (args.models / "scene.rknn").touch()
    (tmp_path / "config").mkdir()
    (tmp_path / "config/rk1828.sha256").write_text("\n".join(files))
    result = __main__.model_identity(args)
    assert result["pose"]["backend"] == "onnx" and result["scene"]["backend"] == "rknn"
    assert result["sr"]["sdk"] == "1.0.0" and result["sr"]["weight"]
    p.with_suffix(".weight").write_bytes(b"stale")
    with pytest.raises(ValueError, match="weight"):
        __main__.model_identity(args)
