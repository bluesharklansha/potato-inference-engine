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
export DSV41_VERIFY_PREFILL_BATCH='8' DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
export DSV41_PF_TRACE='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_AB_ORDER DSV41_CPU_EXPERTS 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/meet_time.log 2>&1
echo "rc=$?"
grep -a "PREFILL-BATCH" /tmp/meet_time.log | tail -1 | sed 's/^/  /'
echo "=== 每层 ==="
grep -a "PF\] layer .*/40" /tmp/meet_time.log | sed 's/.*40 *//; s/ ms.*//' \
  | awk '{s+=$1;n++; if($1>mx)mx=$1} END {printf "  %d 层 合计 %.0f ms 平均 %.1f ms/层 最大 %.0f\n", n, s, s/n, mx}'
grep -a "PF\] layer .*/40" /tmp/meet_time.log | tail -3 | sed 's/^/  /'
