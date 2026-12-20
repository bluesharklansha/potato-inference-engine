#!/usr/bin/env bash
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
export DSV41_PPL_IDS="$PWD/docs/ppl-zh.txt.ids"
unset DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_CED_KV \
      DSV41_AB_LAYERS_DIR 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
echo "=== 修复后 PPL（GSQ，同一串 511 id）==="
bash tools/safe_run.sh /tmp/ppl_after_fix.log -- timeout -k 5 2700 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
grep -a "PPL\]" /tmp/ppl_after_fix.log | tail -3 | sed 's/^/  /'
grep -a "预热" /tmp/ppl_after_fix.log | tail -1 | sed 's/^/  /'
