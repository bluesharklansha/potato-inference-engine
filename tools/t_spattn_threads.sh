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
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='2048'
export DSV41_VERIFY_PREFILL_BATCH='200'
export DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_NO_CED DSV41_AB_ORDER DSV41_CPU_EXPERTS DSV41_PF_TRACE DSV41_PF_ATTN_PROF 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "不干净"; exit 3; }

for T in 1 0; do
  if [ "$T" = "1" ]; then export DSV41_ATTN_THREADS=1; else unset DSV41_ATTN_THREADS; fi
  echo "=== ATTN_THREADS=$T ==="
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/spth_$T.log 2>&1
  grep -a "mode=batch" /tmp/spth_$T.log | tail -1 | sed 's/^/  /'
done
