#!/usr/bin/env bash
# 同一份中文文本，不同上下文长度：判断 PPL 是否随长度恶化（压缩路径嫌疑）
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_CPU_EXPERTS='0'
unset DSV41_PPL DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 \
      DSV41_ATTN_BATCH DSV41_CED_KV 2>/dev/null || true

ALL="$(cat docs/ppl-zh.txt.ids)"
T="$(cygpath -u "${LOCALAPPDATA}")/Temp"

first=1
for N in 8 16 32 64 128; do
  echo "$ALL" | tr ' ' '\n' | head -n "$N" | tr '\n' ' ' > "$T/zh$N.ids"
  LOG="/tmp/ppl_zh$N.log"
  if [ "$first" = "1" ]; then
    DSV41_PPL_IDS="$T/zh$N.ids" bash tools/safe_run.sh "$LOG" \
      -- timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
    first=0
  else
    DSV41_PPL_IDS="$T/zh$N.ids" timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > "$LOG" 2>&1
  fi
  r=$(grep -a "PPL\] token=" "$LOG" | tail -1)
  printf '  n=%-4s %s\n' "$N" "$r"
done
