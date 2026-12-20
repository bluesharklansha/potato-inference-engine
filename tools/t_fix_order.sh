#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
echo "=== 构建 ==="
bash tools/build_e2e.sh > /tmp/b_fixorder.log 2>&1
echo "  rc=$?"
grep -a "error C" /tmp/b_fixorder.log | head -5 | sed 's/^/  /'
tail -2 /tmp/b_fixorder.log | sed 's/^/  /'
if [ ! -f "$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe" ]; then
  echo "  构建失败"; exit 1
fi

echo
echo "=== UD 上生成 8 token（默认配置，CPU lane 开）==="
bash tools/gpu_clean.sh --quiet || { echo " 机器不干净"; exit 3; }
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='203'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH \
      DSV41_CED_KV DSV41_AB_LAYERS_DIR DSV41_CPU_EXPERTS 2>/dev/null || true
MODELS=(
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00002-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00003-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00004-of-00005.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf"
)
timeout -k 5 2700 "$EXE" "${MODELS[@]}" --gen 8 > /tmp/order_ud.log 2>&1
echo "  rc=$?"
grep -a "解码文本" /tmp/order_ud.log | tail -1 | sed 's/^/  /'
grep -a "生成 token id" /tmp/order_ud.log | tail -1 | sed 's/^/  /'
grep -a "平均每 token" /tmp/order_ud.log | tail -1 | sed 's/^/  /'
