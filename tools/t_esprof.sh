#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
LOCK=tools/gpu_lock.sh
bash $LOCK wait main 1800 || exit 3
trap 'bash $LOCK release main' EXIT

EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='2048'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
export DSV41_VERIFY_PREFILL_BATCH='200'
export DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
export DSV41_PF_SEG='1'
export DSV41_ES_PROF='1'
export DSV41_POOL_STATS='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_NO_CED DSV41_PF_TRACE DSV41_PF_ATTN_PROF DSV41_CPU_EXPERTS 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/esprof200.log 2>&1
echo "rc=$?"
grep -a "ESPROF\]" /tmp/esprof200.log | tail -6
grep -a "PFSEG\]" /tmp/esprof200.log | tail -4
grep -a "mode=batch" /tmp/esprof200.log | tail -1
