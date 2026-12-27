#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00002-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00003-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00004-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='203'
export DSV41_POOL_STATS='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH \
      DSV41_CED_KV DSV41_AB_LAYERS_DIR DSV41_CPU_EXPERTS 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
timeout -k 5 2700 "$EXE" "${MODELS[@]}" --gen 8 > /tmp/resid_ud.log 2>&1
echo "rc=$?"
grep -a "解码文本" /tmp/resid_ud.log | tail -1 | sed 's/^/  /'
grep -a "生成 token id" /tmp/resid_ud.log | tail -1 | sed 's/^/  /'
grep -a "平均每 token" /tmp/resid_ud.log | tail -1 | sed 's/^/  /'
echo "=== 池统计 ==="
grep -a -A6 "POOLSTATS" /tmp/resid_ud.log | head -24 | sed 's/^/  /'
