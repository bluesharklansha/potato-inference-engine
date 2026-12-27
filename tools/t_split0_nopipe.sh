#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
LOCK=tools/gpu_lock.sh
bash $LOCK status >/dev/null 2>&1 || { echo "GPU 被占，先不跑"; bash $LOCK status; exit 3; }
bash $LOCK acquire main "split=0 + NO_POOL_PIPE test" || exit 3
trap 'bash $LOCK release main' EXIT

EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_EXPERT_SPLIT=0 DSV41_NO_POOL_PIPE=1
unset DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH 2>/dev/null || true

timeout -k 5 600 "$EXE" "${GSQ[@]}" --gen 8 > /tmp/split0_nopipe.log 2>&1
echo "rc=$?"
grep -a "平均每 token\|解码文本" /tmp/split0_nopipe.log | tail -2
grep -a "ESPATH\]" /tmp/split0_nopipe.log | head -3
