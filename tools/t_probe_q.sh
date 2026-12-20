#!/usr/bin/env bash
# 任务级测试：喂「中国的首都是」，看下一个 token 的 top-5 是什么
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build-diag/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
T="$(cygpath -u "${LOCALAPPDATA}")/Temp"
# 17607 2793 3139 = 中国的首都是（子 Agent 的 diag_tok_check 实测）；
# 末尾再放一个占位 id，让 PPL 循环能对倒数第二个位置算一次预测
echo "17607 2793 3139 17607" > "$T/probe1.ids"

export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='64' DSV41_CPU_EXPERTS='0'
export DSV41_PPL_IDS="$T/probe1.ids"
export DSV41_PPL_TOPK='1'
unset DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_CED_KV 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/probe1.log 2>&1
echo "rc=$?"
grep -aE "\[PPL\]|\[TOPK\]|top" /tmp/probe1.log | tail -20 | sed 's/^/  /'
