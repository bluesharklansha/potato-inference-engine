#!/usr/bin/env bash
# comp_ablate.sh -- attn.comp 消融：正常 vs NO_ACTQ vs NO_ROPE（仅计时，数值会变）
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
      DSV41_WARM_UP DSV41_NO_ACTQ DSV41_NO_ROPE 2>/dev/null || true
for cfg in normal noactq norope normal2; do
  log="/tmp/ops-comp-$cfg.log"
  case "$cfg" in
    noactq) DSV41_NO_ACTQ=1 timeout -k 5 300 "$EXE" "${M[@]}" --gen 3 > "$log" 2>&1 ;;
    norope) DSV41_NO_ROPE=1 timeout -k 5 300 "$EXE" "${M[@]}" --gen 3 > "$log" 2>&1 ;;
    *) timeout -k 5 300 "$EXE" "${M[@]}" --gen 3 > "$log" 2>&1 ;;
  esac
  echo "=== $cfg rc=$? ==="
  grep -a "STAGE\] pos=2 " -A1 "$log" | head -2
  grep -a "  moe " "$log" | tail -1
  grep -a "平均每 token" "$log" | tail -1
done
