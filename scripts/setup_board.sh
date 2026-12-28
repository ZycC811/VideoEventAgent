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
if [[ -f vendor/rknn_api.h && -f vendor/rknn3_api.h && -f vendor/float16.h ]]; then
    python3 scripts/fetch_sdk.py --offline --header-only
else
    python3 scripts/fetch_sdk.py --header-only
fi
mkdir -p build
g++ -O2 -std=c++17 -fPIC -shared -Ivendor native/rk3588.cpp -o build/librkvision.so -lrknnrt
g++ -O2 -std=c++17 -fPIC -shared -Ivendor native/rk1828.cpp -o build/librk1828.so -ldl
ldd build/librkvision.so
ldd build/librk1828.so
sha256sum -c config/models.sha256 --quiet
if [[ -d models/rk1828 ]]; then
    sha256sum -c config/rk1828.sha256 --quiet
    echo "RK1828 视觉自检 .venv/bin/python -m edge check-models --backend rk1828 --out runs/check-1828"
else
    echo "缺少 RK1828 模型，请从同版 Release 补充 models/rk1828"
fi
echo "RK3588 视觉自检 .venv/bin/python -m edge check-models --out runs/check"
