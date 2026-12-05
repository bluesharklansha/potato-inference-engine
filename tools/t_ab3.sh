#!/usr/bin/env bash
# 干净对照：单卡 vs 双卡，有无 CPU lane（带逐层打印）
set -u
cd "$(dirname "$0")/.." || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_TEMP='0'
export DSV41_MAX_SEQ='512'
export DSV41_VERIFY_PREFILL_BATCH="${NB:-4}"
export DSV41_ENABLE_S2='1'
export DSV41_PF_TRACE='1'          # 关键：没有它就没有逐层耗时
unset DSV41_RESIDENT_GPU DSV41_AB_ORDER DSV41_UNION_MICRO \
      DSV41_UNION_MICRO_ALL DSV41_MOE_AB 2>/dev/null || true

run_one() {
  export DSV41_GPUS="$1" DSV41_CPU_EXPERTS="$2"
  bash tools/safe_run.sh "$4" -- timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
  local n tot avg l2
  n=$(grep -ac 'layer .*/40' "$4")
  tot=$(grep -a 'layer .*/40' "$4" | sed 's/.*40 *//; s/ ms.*//' | awk '{s+=$1} END {print s+0}')
  avg=$(awk -v t="${tot:-0}" -v c="${n:-1}" 'BEGIN{ if (c<=0) c=1; printf "%.1f", t/c }')
  l2=$(grep -a "PREFILL-BATCH" "$4" | head -1 | sed -n 's/.*l2=\([0-9.e+]*\).*/\1/p')
  printf '  %-26s %2s层 合计%6s ms 平均%7s ms/层  l2=%s\n' "$3" "${n:-0}" "${tot:-0}" "$avg" "$l2"
}

echo "n=${NB:-4}  三组对照"
echo
run_one "0,1" 2 "双卡 + 2 CPU 任务" /tmp/cmpA.log
run_one "0,1" 0 "双卡 + 无 CPU"     /tmp/cmpB.log
run_one "0"   0 "单卡 + 无 CPU"     /tmp/cmpC.log
echo
echo "=== 分工 ==="
for f in /tmp/cmpA.log /tmp/cmpB.log /tmp/cmpC.log; do
  echo "  $(basename "$f"):"
  grep -a "union 分工" "$f" | head -2 | sed 's/^/    /'
done
