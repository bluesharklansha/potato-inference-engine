#!/usr/bin/env bash
# 逐层定位 prefill vs token 的分叉层
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
ROOT="$(cygpath -u "${LOCALAPPDATA}")/Temp/abl"
rm -rf "$ROOT"; mkdir -p "$ROOT/prefill" "$ROOT/token"

export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS='0' DSV41_VERIFY_PREFILL_BATCH='8'
unset DSV41_ATTN_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE DSV41_CED_PROBE DSV41_VERIFY_SEQ 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== A：批量 prefill（dump 到 prefill/）==="
DSV41_AB_LAYERS_DIR="$ROOT/prefill" bash tools/safe_run.sh /tmp/abl_A.log \
  -- timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
grep -a "PREFILL-BATCH" /tmp/abl_A.log | sed 's/^/  /'
echo "  dump 文件数: $(ls "$ROOT/prefill" | wc -l)"

echo
echo "=== C：全部逐 token（dump 到 token/）==="
DSV41_AB_LAYERS_DIR="$ROOT/token" DSV41_VERIFY_SEQ=1 timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/abl_C.log 2>&1
grep -a "PREFILL-BATCH" /tmp/abl_C.log | sed 's/^/  /'
echo "  dump 文件数: $(ls "$ROOT/token" | wc -l)"

echo
echo "=== 逐层对比 ==="
python tools/abl_cmp.py
head -20 docs/_abl_layers.txt | sed 's/^/  /'
