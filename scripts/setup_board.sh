#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == aarch64 ]] || { echo "仅在 aarch64 Linux 主机执行"; exit 1; }
python3 -c 'import sys; assert sys.version_info[:2]==(3,10), "离线包要求 Python 3.10"'
if [[ -d wheels ]]; then
    sha256sum -c config/wheels.sha256 --quiet
    python3 -m venv --without-pip .venv
    PYTHONPATH="$PWD/wheels/pip-24.3.1-py3-none-any.whl" .venv/bin/python -m pip install \
        --no-index --find-links wheels pip==24.3.1 -r requirements.txt
else
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -c 'import cv2, numpy, supervision, jsonschema, onnxruntime; print("OpenCV",cv2.__version__)'
if [[ -f vendor/rknn_api.h ]]; then
    python3 scripts/fetch_sdk.py --offline --header-only
else
    python3 scripts/fetch_sdk.py --header-only
fi
mkdir -p build
g++ -O2 -std=c++17 -fPIC -shared -Ivendor native/rk3588.cpp -o build/librkvision.so -lrknnrt
ldd build/librkvision.so
sha256sum -c config/models.sha256 --quiet
echo "RK3588 环境已准备，请运行 .venv/bin/python -m edge check-models --out runs/check"
