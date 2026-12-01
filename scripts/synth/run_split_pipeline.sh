#!/usr/bin/env bash
# 把 gen -> sparsify -> 复核 串起来跑一遍。
#
# 用法：
#   SRC=/path/to/real-gguf OUT=/path/to/synth bash run_split_pipeline.sh
# 默认值只是占位，请务必用环境变量指定。
set -uo pipefail

SRC=${SRC:-/d/path/to/real-gguf}
OUT=${OUT:-/d/synth}
HERE=$(cd "$(dirname "$0")" && pwd)

echo "SRC=$SRC"
echo "OUT=$OUT"
echo "脚本目录=$HERE"
echo

if [ ! -d "$SRC" ]; then
  echo "源目录不存在：$SRC"
  echo "用法：SRC=<真 GGUF 所在目录> OUT=<输出目录> bash $0"
  exit 2
fi
if [ "$SRC" = "/d/path/to/real-gguf" ]; then
  echo "请用 SRC=... OUT=... 指定真实路径（当前是占位默认值）"
  exit 2
fi

echo "=== 1) gen_gguf_headers.py ==="
python "$HERE/gen_gguf_headers.py" --src-dir "$SRC" --out-dir "$OUT" || exit 3

echo
echo "=== 2) sparsify_gguf.py ==="
python "$HERE/sparsify_gguf.py" --manifest "$OUT/manifest.json" || exit 4

echo
echo "=== 3) sparsify_gguf.py --verify-only ==="
python "$HERE/sparsify_gguf.py" --manifest "$OUT/manifest.json" --verify-only

echo
echo "=== 4) fsutil 复核（Windows）==="
if command -v fsutil >/dev/null 2>&1; then
  for f in "$OUT"/*.gguf; do
    echo "  $(basename "$f"): $(fsutil sparse queryflag "$(cygpath -w "$f")" 2>&1 | tail -1)"
  done
else
  echo "  （非 Windows，跳过）"
fi

echo
echo "完成。模型留在 $OUT；不要上传（逻辑大小=真实模型大小）。"
