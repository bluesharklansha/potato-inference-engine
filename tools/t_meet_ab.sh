#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_VERIFY_PREFILL_BATCH='8'
export DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
export DSV41_AB_ORDER='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_PF_TRACE DSV41_CED_KV DSV41_AB_LAYERS_DIR 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/meet_ab.log 2>&1
echo "rc=$?"
echo "=== AB_ORDER（并集 vs 主机路由顺序重算）==="
grep -a "AB\]\|ab_order\|maxdiff\|ABORDER" /tmp/meet_ab.log | tail -10 | sed 's/^/  /'
echo "=== PREFILL ==="
grep -a "PREFILL-BATCH" /tmp/meet_ab.log | tail -2 | sed 's/^/  /'
echo "=== cpu task / 分工 ==="
grep -a "cpu task\|union 分工" /tmp/meet_ab.log | head -8 | sed 's/^/  /'
