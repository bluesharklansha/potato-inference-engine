#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE_OLD=/tmp/dsv41build-ok/build/dsv41_e2e_test.exe
EXE_NEW="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00002-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00003-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00004-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='203'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== 旧版 01888a2 + UD 权重 ==="
timeout -k 5 2700 "$EXE_OLD" "${MODELS[@]}" --gen 8 > /tmp/ud_old.log 2>&1
echo "rc=$?"
grep -a "解码文本\|平均每 token\|生成 token id" /tmp/ud_old.log | tail -4 | sed 's/^/  /'
