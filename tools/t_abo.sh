#!/usr/bin/env bash
# B 第一步：并集 vs 主机按路由顺序重算
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=/tmp/abo.log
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
export DSV41_CPU_EXPERTS='1'
export DSV41_VERIFY_PREFILL_BATCH='4'
export DSV41_ENABLE_S2='1'
export DSV41_AB_ORDER='1'
unset DSV41_PF_TRACE DSV41_UNION_MICRO DSV41_UNION_MICRO_ALL DSV41_MOE_AB 2>/dev/null || true

bash tools/safe_run.sh "$LOG" -- timeout -k 5 900 "$EXE" "${MODELS[@]}" --gen 1
echo
echo "=== ABO layer 0..3 ==="
grep -a "ABO. layer= [0-3] " "$LOG" | head -8
echo "=== ABO 最后 4 条 ==="
grep -a "ABO" "$LOG" | tail -4
echo "=== 结果 ==="
grep -a "PREFILL-BATCH" "$LOG" | head -1
