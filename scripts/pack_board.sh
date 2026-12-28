#!/usr/bin/env bash
# Run on the build host. Include only versioned code and explicitly checked assets.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(realpath -m "${1:-../VideoEventAgent-board.tar.gz}")
[[ ! -e $dest ]] || { echo "已有同名文件 $dest"; exit 1; }
git diff --quiet HEAD -- || { echo '请先提交本次打包所用的源码'; exit 1; }
sha256sum -c config/models.sha256 --quiet
sha256sum -c config/wheels.sha256 --quiet
python3 scripts/fetch_sdk.py --offline
stage=$(mktemp -d "$PWD/../.board-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/VideoEventAgent"
git archive HEAD | tar x -C "$stage/VideoEventAgent"
git rev-parse HEAD > "$stage/VideoEventAgent/BUILD_COMMIT"
awk '{print $2}' config/models.sha256 config/wheels.sha256 | while read -r path; do
    [[ ! -L "$path" && -f "$path" ]] || exit 1
    cp --parents "$path" "$stage/VideoEventAgent"
done
mkdir -p "$stage/VideoEventAgent/vendor"
cp vendor/{rknn_api.h,librknn3_api.so,librknn3_api_native.so,librknn3_api_rkcp.so,rkllm3-server,rknn3_transfer_proxy,*LICENSE} "$stage/VideoEventAgent/vendor/"
# Normalize mtimes, owner and access bits so the local and release builds can be compared.
tar -C "$stage" --format=gnu --sort=name --mtime="@$(git log -1 --format=%ct)" \
    --owner=0 --group=0 --numeric-owner --mode='u=rwX,go=rX' -cf - VideoEventAgent \
    | gzip -n -1 > "$dest"
(cd "$(dirname "$dest")" && sha256sum "$(basename "$dest")" > "$(basename "$dest").sha256")
