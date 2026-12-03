#!/usr/bin/env bash
# S1 验证：热态 prefill，看 S1 是否启用、每层耗时、数值
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=/tmp/s1_v2.log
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
export DSV41_PF_TRACE='1'
export DSV41_ENABLE_S2='1'
unset DSV41_NO_S1 DSV41_UNION_MICRO DSV41_UNION_MICRO_ALL DSV41_MOE_AB 2>/dev/null || true

bash tools/safe_run.sh "$LOG" -- timeout -k 5 900 "$EXE" "${MODELS[@]}" --gen 1
echo
echo "=== S1 探测 / 失败原因 ==="
grep -a "\[S1\]" "$LOG" | head -4
echo
echo "=== 逐层（后 4 层）==="
grep -a "layer .*/40" "$LOG" | tail -4
echo
echo "=== 结果 ==="
grep -a "PREFILL-BATCH" "$LOG" | head -1
grep -a "结束 pid=" "$LOG" | tail -1
echo "=== 错误计数 ==="
grep -aicE "分配失败|H2D 失败|illegal" "$LOG" || true
