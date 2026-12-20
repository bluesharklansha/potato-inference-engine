#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
echo "=== 重建 ==="
bash tools/build_e2e.sh 2>&1 | tail -3 | sed 's/^/  /'
echo
echo "=== 验证：UD 上生成 8 token ==="
bash tools/gpu_clean.sh --quiet || { echo " 机器不干净"; exit 3; }
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='203'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH \
      DSV41_CED_KV DSV41_AB_LAYERS_DIR 2>/dev/null || true
MODELS=(
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00002-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00003-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00004-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf"
)
timeout -k 5 2700 "$EXE" "${MODELS[@]}" --gen 8 > /tmp/fix_ud.log 2>&1
echo "  rc=$?"
grep -a "解码文本\|生成 token id\|平均每 token" /tmp/fix_ud.log | tail -3 | sed 's/^/  /'
echo
echo "对照：修复前 解码文本 = '   [   ]         '"
