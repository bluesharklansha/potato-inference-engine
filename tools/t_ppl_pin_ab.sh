#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
LOCK=tools/gpu_lock.sh
bash $LOCK wait main 1800 || exit 3
trap 'bash $LOCK release main' EXIT

export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
export DSV41_PPL_IDS='docs/ppl-zh.txt.ids'
export DSV41_CPU_EXPERTS='0'
unset DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_PF_SEG \
      DSV41_ES_PROF DSV41_PF_ATTN_PROF DSV41_PF_TRACE DSV41_STAGE_PROF DSV41_NO_PIN_STAGE 2>/dev/null || true

GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"

echo "=== A: pinned 开启（默认）==="
timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 0 > /tmp/ppl_pin_on.log 2>&1
grep -a "PPL\] token=" /tmp/ppl_pin_on.log | tail -1

echo "=== B: pinned 关闭（DSV41_NO_PIN_STAGE=1）==="
DSV41_NO_PIN_STAGE=1 timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 0 > /tmp/ppl_pin_off.log 2>&1
grep -a "PPL\] token=" /tmp/ppl_pin_off.log | tail -1
