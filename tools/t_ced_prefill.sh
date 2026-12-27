#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_VERIFY_PREFILL_BATCH='200'
export DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
export DSV41_PF_TRACE='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_AB_ORDER DSV41_CPU_EXPERTS DSV41_NO_CED 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== CED off（DSV41_NO_CED=1）==="
DSV41_NO_CED=1 timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/ced_off.log 2>&1
grep -a "PREFILL-BATCH" /tmp/ced_off.log | tail -2 | sed 's/^/  /'
grep -a "PF\] layer .*/40" /tmp/ced_off.log | sed 's/.*40 *//; s/ ms.*//' \
  | awk '{s+=$1;n++} END {printf "  %d 层 合计 %.0f ms 平均 %.1f\n", n, s, s/n}'

echo
echo "=== CED on（默认）==="
bash tools/safe_run.sh /tmp/ced_on.log -- timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 >/dev/null 2>&1
grep -a "PREFILL-BATCH" /tmp/ced_on.log | tail -2 | sed 's/^/  /'
grep -a "PF\] layer .*/40" /tmp/ced_on.log | sed 's/.*40 *//; s/ ms.*//' \
  | awk '{s+=$1;n++} END {printf "  %d 层 合计 %.0f ms 平均 %.1f\n", n, s, s/n}'
