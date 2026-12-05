#!/usr/bin/env bash
# 批量前向的耗时曲线 T(n)：判定投机是否值得做的唯一硬数据
# 第一次带预热，之后靠页缓存保持热态，跳过预热以省时间
set -u
cd "$(dirname "$0")/.." || exit 1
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
export DSV41_CPU_EXPERTS='0'      # 已测：n 小时 CPU lane 是负收益
export DSV41_ENABLE_S2='1'
export DSV41_ATTN_BATCH='1'       # S3 批量 attention
export DSV41_PF_TRACE='1'
unset DSV41_VERIFY_SEQ DSV41_AB_ORDER DSV41_UNION_MICRO \
      DSV41_UNION_MICRO_ALL DSV41_MOE_AB 2>/dev/null || true

RESULT=/tmp/prefill_curve.txt
: > "$RESULT"

first=1
for N in 1 2 3 4 6 8 16; do
  export DSV41_VERIFY_PREFILL_BATCH="$N"
  LOG="/tmp/curve_n${N}.log"
  if [ "$first" -eq 1 ]; then
    bash tools/safe_run.sh "$LOG" -- timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
    first=0
  else
    unset DSV41_WARM_UP DSV41_WARM_MAX_GIB
    timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 > "$LOG" 2>&1
  fi
  tot=$(grep -a 'layer .*/40' "$LOG" | sed 's/.*40 *//; s/ ms.*//' | awk '{s+=$1} END {print s+0}')
  cnt=$(grep -ac 'layer .*/40' "$LOG")
  l2=$(grep -a "PREFILL-BATCH" "$LOG" | head -1 | sed -n 's/.*l2=\([0-9.e+]*\).*/\1/p')
  printf 'n=%-3s 层=%-2s 合计=%6s ms  l2=%s\n' "$N" "$cnt" "$tot" "$l2"
  echo "$N $tot" >> "$RESULT"
done

echo
echo "=== T(n) 曲线与边际成本 ==="
awk 'NR>1 {marg=($2-prev)/($1-prevn); printf "  n=%-3s T=%6s ms   边际 m=%.1f ms/token\n", $1, $2, marg}
     {prev=$2; prevn=$1} END {printf "  n=%-3s T=%6s ms\n", $1, $2}' "$RESULT"
echo
echo "=== 对照：decode 稳态 918 ms/token ==="
