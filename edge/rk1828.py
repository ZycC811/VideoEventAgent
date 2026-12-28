"""One lazy RKNN3 context per pipeline shared by screening and verification."""

import ctypes as C
from pathlib import Path
from threading import Lock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "build/librk1828.so"
RUNTIMES = {
    "1.0.0": Path("/usr/lib/librknn3_api.so"),
    "1.1.0": ROOT / "vendor/librknn3_api.so",
}


def model_path(folder, sdk, name):
    return folder / "rk1828" / sdk / f"{name}.rknn"


class RK1828:
    def __init__(self, sdk):
        self.sdk = sdk
        self.lock = Lock()
        self.loaded = None
        self.lib = lib = C.CDLL(str(BRIDGE))
        lib.vea_open.argtypes = [C.c_char_p, C.c_char_p]
        lib.vea_open.restype = C.c_void_p
        lib.vea_load.argtypes = [
            C.c_void_p,
            C.c_char_p,
            C.c_char_p,
            C.c_uint32,
            C.POINTER(C.c_uint32),
            C.c_uint32,
        ]
        lib.vea_run.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
        lib.vea_close.argtypes = [C.c_void_p]
        lib.vea_close.restype = None
        lib.vea_error.argtypes = []
        lib.vea_error.restype = C.c_char_p
        self.handle = lib.vea_open(bytes(RUNTIMES[sdk]), sdk.encode())
        if not self.handle:
            raise RuntimeError(self.error())

    def error(self):
        return f"RK1828 SDK {self.sdk} " + self.lib.vea_error().decode(errors="replace")

    def infer(self, graph, rgb):
        src = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        dst = np.empty(graph.shape, dtype=np.float32)
        with self.lock:
            if not self.handle:
                raise RuntimeError("RK1828 已关闭")
            if self.loaded is not graph:
                self.loaded = None
                dims = (C.c_uint32 * len(graph.shape))(*graph.shape)
                if self.lib.vea_load(
                    self.handle,
                    bytes(graph.path),
                    bytes(graph.path.with_suffix(".weight")),
                    graph.side,
                    dims,
                    len(dims),
                ):
                    raise RuntimeError(f"{graph.name} 加载失败 {self.error()}")
                self.loaded = graph
            if self.lib.vea_run(self.handle, src.ctypes.data, src.nbytes, dst.ctypes.data, dst.nbytes):
                self.loaded = None
                raise RuntimeError(f"{graph.name} 推理失败 {self.error()}")
        return dst

    def close(self):
        with self.lock:
            if self.handle:
                self.lib.vea_close(self.handle)
                self.handle = self.loaded = None
