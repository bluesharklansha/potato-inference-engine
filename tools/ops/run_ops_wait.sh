#!/usr/bin/env bash
# run_ops_wait.sh -- wait 抢 GPU 软锁后，用 ops 构建跑热态 e2e（--gen 8，带 STAGE_PROF）
# 用法: TAG=bf16 N=2 bash tools/ops/run_ops_wait.sh
set -u
ROOT="/f/DSH工作区/推理引擎-ops"
LOCK="$ROOT/tools/ops/gpu_lock.sh"
EXE="/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_e2e_test.exe"
TAG="${TAG:-run}"
N="${N:-1}"
GEN="${GEN:-8}"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
bash "$LOCK" wait ops 1800 || exit 3
trap 'bash "$LOCK" release ops >/dev/null 2>&1' EXIT
bash "$ROOT/tools/gpu_clean.sh" --quiet || { echo "GPU 不干净"; exit 3; }
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_STAGE_PROF=1
unset DSV41_PPL DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 \
      DSV41_ATTN_BATCH DSV41_CPU_EXPERTS DSV41_CPU_THREADS DSV41_ATTN_THREADS \
      DSV41_NO_MT DSV41_EXPERT_SPLIT DSV41_OLD_GEN DSV41_CPU_GEMV_ROWS \
      DSV41_PREFETCH DSV41_ROUTE_MT DSV41_WARM_UP 2>/dev/null || true
for i in $(seq 1 "$N"); do
  log="/tmp/ops-${TAG}_$i.log"
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen "$GEN" > "$log" 2>&1
  rc=$?
  echo "[$TAG $i] rc=$rc $(grep -a '平均每 token' "$log" | tail -1 | sed 's/.*平均每 token //') | $(grep -a '解码文本' "$log" | tail -1) | $(grep -a 'STAGE\] pos=' "$log" | tail -1 | sed 's/.*总计 //')"
  echo "   log=$log"
done
