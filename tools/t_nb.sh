#!/usr/bin/env bash
# 大 batch 下的并集复用率与耗时
set -u
cd "$(dirname "$0")/.." || exit 1
NB="${NB:-16}"
LOG="/tmp/nb${NB}.log"
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1'
export DSV41_TEMP='0'
export DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS="${CPU_EXPERTS:-2}"
export DSV41_VERIFY_PREFILL_BATCH="$NB"
export DSV41_ENABLE_S2='1'
export DSV41_PF_TRACE='1'
unset DSV41_RESIDENT_GPU DSV41_AB_ORDER DSV41_UNION_MICRO DSV41_UNION_MICRO_ALL DSV41_MOE_AB 2>/dev/null || true

echo "nb=$NB  CPU_EXPERTS=$DSV41_CPU_EXPERTS  日志=$LOG"
bash tools/safe_run.sh "$LOG" -- timeout -k 5 2700 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
echo "rc=$?"
echo
echo "=== 复用率（命中分布）==="
grep -a "命中分布" "$LOG" | head -3 | sed 's/^/  /'
echo
echo "=== 每层（后 3 层）==="
grep -a 'layer .*/40' "$LOG" | tail -3 | sed 's/^/  /'
echo "=== 合计 ==="
grep -a 'layer .*/40' "$LOG" | sed 's/.*40 *//; s/ ms.*//' \
  | awk '{s+=$1;n++;if($1>mx)mx=$1} END {printf "  %d 层 合计 %.0f ms 平均 %.1f ms/层 最大 %.0f\n", n, s, s/n, mx}'
echo "=== 结果 ==="
grep -a "PREFILL-BATCH" "$LOG" | head -1 | sed 's/^/  /'
