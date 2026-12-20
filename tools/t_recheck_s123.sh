#!/usr/bin/env bash
# 复测：修复求和顺序之后，S1/S2/S3 的批量 prefill 是否还能正常接上
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_CPU_EXPERTS='0'
export DSV41_VERIFY_PREFILL_BATCH='8'
unset DSV41_PPL_IDS DSV41_PPL DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_CED_KV \
      DSV41_AB_LAYERS_DIR DSV41_VERIFY_SEQ 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== 1) 默认（S1 on, S2 off, S3 off）批量 prefill 8 token ==="
bash tools/safe_run.sh /tmp/st1.log -- timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
grep -a "PREFILL-BATCH" /tmp/st1.log | tail -2 | sed 's/^/  /'

echo
echo "=== 2) S2 + S3 全开（ENABLE_S2=1 ATTN_BATCH=1）==="
DSV41_ENABLE_S2=1 DSV41_ATTN_BATCH=1 timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/st2.log 2>&1
grep -a "PREFILL-BATCH" /tmp/st2.log | tail -2 | sed 's/^/  /'
grep -a "\[PF\]" /tmp/st2.log | tail -2 | sed 's/^/  /'
