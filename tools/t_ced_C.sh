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
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS='0' DSV41_VERIFY_PREFILL_BATCH='8'
unset DSV41_ATTN_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE DSV41_CED_PROBE 2>/dev/null || true
export DSV41_VERIFY_SEQ='1'

echo "=== C：全部逐 token ==="
timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/ced_C.log 2>&1
echo "rc=$?"
grep -a "PREFILL-BATCH" /tmp/ced_C.log | sed 's/^/  /'
echo
cd /f/DSH工作区/推理引擎 && python tools/ced_three.py
