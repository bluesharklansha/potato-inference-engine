#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
LOCK=tools/gpu_lock.sh
bash $LOCK wait main 1800 || exit 3
trap 'bash $LOCK release main' EXIT

export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
export DSV41_PPL_IDS='docs/ppl-zh.txt.ids'
unset DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_PF_SEG \
      DSV41_ES_PROF DSV41_PF_ATTN_PROF DSV41_PF_TRACE DSV41_STAGE_PROF 2>/dev/null || true

GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
BASE="$LOCALAPPDATA/Temp/dsv41build-base/dsv41_e2e_test.exe"
OPS="$LOCALAPPDATA/Temp/dsv41build-ops/build/dsv41_e2e_test.exe"
BASE_U="$(cygpath -u "$BASE")"
OPS_U="$(cygpath -u "$OPS")"

for tag in base ops; do
  if [ "$tag" = "base" ]; then EXE="$BASE_U"; else EXE="$OPS_U"; fi
  echo "=== PPL: $tag ($EXE) ==="
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 0 > "/tmp/ppl_bisect_$tag.log" 2>&1
  grep -a "PPL\] token=" "/tmp/ppl_bisect_$tag.log" | tail -1
done
