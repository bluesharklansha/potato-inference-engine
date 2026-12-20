#!/usr/bin/env bash
# 用**同一份 token id 序列**在 UD 权重上跑 PPL，和 GSQ 对比
# UD 有 engram 表（217 GiB），GSQ 没有（144.6 GiB）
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
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_CPU_EXPERTS='0'
export DSV41_PPL_IDS="$PWD/docs/ppl-zh.txt.ids"
unset DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_CED_KV 2>/dev/null || true

echo "id 序列: $DSV41_PPL_IDS（与 GSQ 同一份，保证可比）"
head -c 80 "$DSV41_PPL_IDS"; echo " ..."
echo
bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
bash tools/safe_run.sh /tmp/ppl_ud.log -- timeout -k 5 2700 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
echo "=== UD 结果 ==="
grep -a "PPL\]" /tmp/ppl_ud.log | tail -4 | sed 's/^/  /'
echo "=== engram 状态 ==="
grep -aiE "engram" /tmp/ppl_ud.log | head -4 | sed 's/^/  /'
echo "=== 预热 ==="
grep -a "预热" /tmp/ppl_ud.log | tail -1 | sed 's/^/  /'
