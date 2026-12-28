"""Fetch pinned Rockchip user-space files locally. Never touch the system proxy."""

import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V11 = "https://raw.githubusercontent.com/airockchip/rknn3-toolkit/af2989a19d1c62468b7194b60c23f6bbea67cead/rknn3-runtime/"
V232 = "https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/"
ITEMS = {
    "rknn3-api/include/rknn3_api.h": "fb8cfc9c4852f1b8525e8836fd5fbb7a02ffb725c671f386e28e054368143bbb",
    "rknn3-api/include/float16.h": "6e230c07bbcfd0ea75c64d44d1b07ed3e549a88d4bb6908b4b9941d4a04fb424",
    "TOOLKIT_LICENSE": "d846f57d942c7dfdca7b8b54f9e8bb39e1e226790dc4f5ee205d6fd678961720",
    "SDK_LICENSE": "d005b4a9a787ac1023fc7d353d9f263047e892b4edb9207303915e4a29b93c8e",
    "rknn3-api/Linux/aarch64/librknn3_api.so": "c6d84cf2104658f11d4d0540250c930e13887cce76d2ccf5d6ffed2ef7efed72",
    "rknn3-api/Linux/aarch64/librknn3_api_native.so": "0193c4276eec301c438470c23eaf7692b944fc7a20d2e0a9754a06a010e958d0",
    "rknn3-api/Linux/aarch64/librknn3_api_rkcp.so": "60eae56c3d3a41ef0e263303ec92c317baeed94254910236848bfee30a049648",
    "rkllm3-server/bin/linux-aarch64/rkllm3-server": "fb81d320407db09ce4c1b353dabb66e0fcd1833661fc2afaf99b07f07b466912",
    "rknn3_transfer_proxy/linux-aarch64/rknn3_transfer_proxy": "fa015a5b4c8fc835d74ed6fbc9c171b296f0be336e2dcbd2a81d8c9b9bfefa05",
    "rknn_api.h": "c48e11a6f41b451a5fd1e4ad774ea60252d3d94f78bee9b21ea3d21b21deba9a",
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    p.add_argument("--header-only", action="store_true")
    args = p.parse_args()
    for name, digest in ITEMS.items():
        header = name.endswith(".h")
        if args.header_only and not header:
            continue
        dest = ROOT / "vendor" / Path(name).name
        if dest.exists():
            data = dest.read_bytes()
        elif args.offline:
            raise SystemExit(f"Missing {dest}")
        else:
            url = (V232 if name == "rknn_api.h" else V11) + name
            if name.endswith("LICENSE"):
                url = (
                    V232.split("/rknpu2/")[0]
                    if name == "TOOLKIT_LICENSE"
                    else V11.split("/rknn3-runtime/")[0]
                ) + "/LICENSE"
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"校验失败 {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(data)
        if not dest.suffix and not name.endswith("LICENSE"):
            dest.chmod(0o755)
        print("OK", dest.name)
