#!/usr/bin/env bash
# ab_e2e.sh -- 热态 e2e A/B（基线 92a38d2 vs ops 构建），进程级 ABBA 交替
# 用法: REPS=3 GEN=8 bash tools/ops/ab_e2e.sh
set -u
ROOT="/f/DSH工作区/推理引擎-ops"
BASE_EXE="/c/Users/Bge/AppData/Local/Temp/dsv41build-base/dsv41_e2e_test.exe"
OPS_EXE="/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_e2e_test.exe"
OUT="${OUT_DIR:-/tmp/ops-ab}"
mkdir -p "$OUT"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
LOCK="$ROOT/tools/ops/gpu_lock.sh"
bash "$LOCK" acquire ops "ab_e2e" || exit 3
trap 'bash "$LOCK" release ops >/dev/null 2>&1' EXIT

bash "$ROOT/tools/gpu_clean.sh" --quiet || { echo "GPU 不干净"; exit 3; }

export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_STAGE_PROF='1'
unset DSV41_PPL DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 \
      DSV41_ATTN_BATCH DSV41_CPU_EXPERTS DSV41_CPU_THREADS DSV41_ATTN_THREADS \
      DSV41_NO_MT DSV41_EXPERT_SPLIT DSV41_OLD_GEN DSV41_CPU_GEMV_ROWS \
      DSV41_PREFETCH DSV41_ROUTE_MT 2>/dev/null || true

run_one() { # $1 = exe, $2 = tag, $3 = warm(0/1)
  local log="$OUT/$2.log"
  if [ "$3" = "1" ]; then
    DSV41_WARM_UP=1 DSV41_WARM_MAX_GIB="${WARM_GIB:-180}" \
      timeout -k 5 1800 "$1" "${GSQ[@]}" --gen "${GEN:-8}" > "$log" 2>&1
  else
    timeout -k 5 1800 "$1" "${GSQ[@]}" --gen "${GEN:-8}" > "$log" 2>&1
  fi
  local rc=$?
  local avg=$(grep -a "平均每 token" "$log" | tail -1 | sed 's/.*每 token //')
  local txt=$(grep -a "解码文本" "$log" | tail -1 | cut -c1-90)
  local st=$(grep -a "STAGE\] pos=" "$log" | tail -1 | sed 's/.*总计 //')
  echo "[$2] rc=$rc avg_tok=${avg:-?} last_pos=${st:-?} ${txt}"
  return 0
}

echo "=== prewarm (base, warm=1) ==="
run_one "$BASE_EXE" "prewarm" 1

R="${REPS:-3}"
order=()
for ((i=0;i<R;i++)); do order+=(base ops ops base); done
idx=0
for arm in "${order[@]}"; do
  idx=$((idx+1))
  if [ "$arm" = "base" ]; then
    run_one "$BASE_EXE" "base_$idx" 0
  else
    run_one "$OPS_EXE" "ops_$idx" 0
  fi
done
echo "logs in $OUT"
