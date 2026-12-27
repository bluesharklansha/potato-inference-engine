#!/usr/bin/env bash
# env_sweep.sh -- sweep ROUTE_THREADS / COMP_THREADS in engine (gen 3, stage)
set -u
cd "/f/DSH工作区/推理引擎-ops"
LOCK=tools/ops/gpu_lock.sh
bash "$LOCK" wait ops 1800 || exit 3
trap 'bash "$LOCK" release ops >/dev/null 2>&1' EXIT
bash tools/gpu_clean.sh --quiet || { echo dirty; exit 3; }
EXE=/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_e2e_test.exe
M=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_STAGE_PROF=1
unset DSV41_PPL DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 \
      DSV41_ATTN_BATCH DSV41_CPU_EXPERTS DSV41_CPU_THREADS DSV41_ATTN_THREADS \
      DSV41_WARM_UP DSV41_ROUTE_THREADS DSV41_COMP_THREADS 2>/dev/null || true
for spec in "rt=16" "rt=24" "rt=32" "ct=24" "ct=32" "rt=24,ct=24"; do
  log="/tmp/ops-sweep-${spec//[=,]/_}.log"
  envs=()
  IFS=',' read -ra parts <<< "$spec"
  for p in "${parts[@]}"; do
    case "$p" in
      rt=*) envs+=("DSV41_ROUTE_THREADS=${p#rt=}") ;;
      ct=*) envs+=("DSV41_COMP_THREADS=${p#ct=}") ;;
    esac
  done
  ( for e in "${envs[@]}"; do export "$e"; done
    timeout -k 5 300 "$EXE" "${M[@]}" --gen 3 ) > "$log" 2>&1
  echo "=== $spec rc=$? ==="
  grep -a "STAGE\] pos=2 " -A1 "$log" | head -2
  grep -a "  mhc " "$log" | tail -1
done
