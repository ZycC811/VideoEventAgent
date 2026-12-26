#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
uname -a
python3 -V
free -h
df -h .
command -v rknn-smi >/dev/null && rknn-smi || true
ps -eo pid,args | grep -E '[r]knn3_transfer_proxy|[r]kllm3-server' || true
for bin in /usr/bin/rkllm3-server /usr/bin/rknn3_transfer_proxy vendor/rkllm3-server vendor/rknn3_transfer_proxy; do
    [[ -x "$bin" ]] || continue
    echo "[$bin]"
    sha256sum "$bin"
    if [[ $bin == vendor/* ]]; then
        LD_LIBRARY_PATH="$PWD/vendor" ldd "$bin"
    else
        ldd "$bin"
    fi
done
