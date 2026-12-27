#!/usr/bin/env bash
# prefill_l2.sh -- n=200 prefill-batch logits 复现性检验
# 用法: CPUEXP=0 N=2 TAG=nocpu bash tools/ops/prefill_l2.sh
#   CPUEXP: 传给 DSV41_CPU_EXPERTS 的值；空字符串 = 不设置（默认路径）
set -u
ROOT="/f/DSH工作区/推理引擎-ops"
LOCK="$ROOT/tools/ops/gpu_lock.sh"
EXE="/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_e2e_test.exe"
TAG="${TAG:-o2}"
N="${N:-2}"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
bash "$LOCK" wait ops 1800 || exit 3
trap 'bash "$LOCK" release ops >/dev/null 2>&1' EXIT
bash "$ROOT/tools/gpu_clean.sh" --quiet || { echo "GPU 不干净"; exit 3; }
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_VERIFY_PREFILL_BATCH=200 DSV41_ENABLE_S2="${S2:-1}"
export DSV41_ATTN_BATCH="${ATTNB:-1}"
if [ -n "${CPUEXP:-}" ]; then export DSV41_CPU_EXPERTS="$CPUEXP"; else unset DSV41_CPU_EXPERTS; fi
for i in $(seq 1 "$N"); do
  log="/tmp/l2-${TAG}_$i.log"
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen "${GEN:-1}" > "$log" 2>&1
  rc=$?
  echo "[$TAG $i] rc=$rc $(grep -a 'PREFILL-BATCH' "$log" | tr '\n' ' ')"
  echo "   log=$log"
done
