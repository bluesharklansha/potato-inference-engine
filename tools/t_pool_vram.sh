#!/usr/bin/env bash
# 验证：池容量 vs SH-SLOW（显存超额提交导致的换页）
set -u
cd "$(dirname "$0")/.." || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
bash tools/gpu_clean.sh --quiet || { echo "机器不干净，停止"; exit 3; }

for MB in 6600 5000 3800; do
  LOG="/tmp/pool_${MB}.log"
  echo "=== 池 ${MB} MiB/卡 ==="
  DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' \
  DSV41_CPU_EXPERTS='0' DSV41_RESIDENT_MB="$MB" \
  DSV41_STAGE_PROF='1' \
  timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 2 > "$LOG" 2>&1
  # 第一遍 vs 之后各 40 层汇总
  echo "  共享专家 40 层汇总（按出现顺序）："
  grep -a "\[SH\] 40" "$LOG" | head -3 | sed 's/^/    /'
  echo "  SH-SLOW 条数: $(grep -ac 'SH-SLOW' "$LOG")"
  echo "  峰值显存: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo '?') MiB"
  echo "  稳态: $(grep -a 'STAGE\] pos=' "$LOG" | tail -2 | tr '\n' ' ')"
  echo
done
