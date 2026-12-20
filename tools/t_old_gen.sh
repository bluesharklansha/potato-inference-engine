#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE_OLD=/tmp/dsv41build-ok/build/dsv41_e2e_test.exe
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_S1 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== 11-14 的版本（01888a2）生成 8 token ==="
timeout -k 5 1800 "$EXE_OLD" "${MODELS[@]}" --gen 8 > /tmp/old_gen.log 2>&1
echo "rc=$?"
grep -a "解码文本\|生成 8 个 token\|平均每 token\|生成 token id" /tmp/old_gen.log | tail -5 | sed 's/^/  /'
