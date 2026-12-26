#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${QWEN_DIR:-/home/hzhy/models/Qwen3.5-4B/Qwen3.5-4B-384x384-w4a16-8-28672}
llm="$dir/Qwen3.5-4B-llm"
vision="$dir/Qwen3.5-4B-vision"
for f in "$llm".{rknn,weight,tokenizer.gguf,embed.bin} "$vision".{rknn,weight};do
    [[ -s $f ]] || { echo "缺少模型文件 $f" >&2; exit 1; }
done
python3 scripts/fetch_sdk.py --offline
export LD_LIBRARY_PATH="$PWD/vendor"
# Avoid killing a board service or starting a second proxy on the PCIe device.
mapfile -t proxies < <(pgrep -f '(^|/)rknn3_transfer_proxy( |$)' || true)
proxy_matches() {
    [[ ${#proxies[@]} -eq 1 ]] || return 1
    local exe="/proc/${proxies[0]}/exe"
    if [[ -r "$exe" ]]; then
        cmp -s "$exe" vendor/rknn3_transfer_proxy
    elif [[ "${CHECK_ROOT_PROXY:-0}" == 1 ]]; then
        sudo cmp -s "$exe" "$PWD/vendor/rknn3_transfer_proxy"
    else
        echo "若代理属于 root，设置 CHECK_ROOT_PROXY=1 仅以 sudo cmp 核对代理二进制。" >&2
        return 1
    fi
}
if ! proxy_matches; then
    echo "未确认唯一的 1.1.0 代理，停止启动。先检查 bash scripts/board_status.sh 和 README 的版本切换步骤。" >&2
    exit 2
fi
ldd vendor/rkllm3-server | grep -F "=> $PWD/vendor/librknn3_api.so"
exec "$PWD/vendor/rkllm3-server" --alias Qwen3.5-4B \
    -m "$llm.rknn" --weight "$llm.weight" --vocab "$llm.tokenizer.gguf" --embed "$llm.embed.bin" \
    --model2 "$vision.rknn" --weight2 "$vision.weight" \
    --img-start '<|vision_start|>' --img-end '<|vision_end|>' --img-content '<|image_pad|>' \
    --img-width 384 --img-height 384 --host 127.0.0.1 --port "${PORT:-8080}" \
    -c "${CTX_SIZE:-8192}" -n 2048 --n-session 1 --top-k 1 --reasoning auto
