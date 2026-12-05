#!/usr/bin/env bash
# PPL 测量（预热 + docs/ppl-zh.txt）
set -u
cd "$(dirname "$0")/.." || exit 1
LOG="${LOG:-/tmp/ppl_cur.log}"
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
export DSV41_CPU_EXPERTS='0'
export DSV41_PPL="$PWD/docs/ppl-zh.txt"
unset DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE 2>/dev/null || true

echo "PPL 语料: $DSV41_PPL"
bash tools/safe_run.sh "$LOG" -- timeout -k 5 2400 "$EXE" "${MODELS[@]}" --gen 2
echo
echo "=== PPL 结果 ==="
grep -aiE "NLL|PPL|平均每 token" "$LOG" | tail -6 | sed 's/^/  /'
echo "=== 预热 ==="
grep -a "预热" "$LOG" | tail -1 | sed 's/^/  /'
