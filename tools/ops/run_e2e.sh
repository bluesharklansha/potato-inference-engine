#!/usr/bin/env bash
# run_e2e.sh -- run e2e with the ops build dir (clean-gpu gate first)
# usage: run_e2e.sh <log> [--gen N] ...
#   env: STAGE=1 stage profile (default on); WARM=1 warm up (default off)
set -u
LOG="${1:?usage: run_e2e.sh <log>}"
shift
ROOT="/f/DSH工作区/推理引擎-ops"
EXE="/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_e2e_test.exe"
[ -x "$EXE" ] || { echo "missing $EXE"; exit 4; }
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
bash "$ROOT/tools/gpu_clean.sh" --quiet || {
  echo "GPU not clean, refusing"; bash "$ROOT/tools/gpu_clean.sh" | tail -8; exit 3;
}
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
G=${STAGE:-1}
[ "$G" = "1" ] && export DSV41_STAGE_PROF='1'
if [ "${WARM:-0}" = "1" ]; then export DSV41_WARM_UP=1 DSV41_WARM_MAX_GIB="${WARM_GIB:-200}"; fi
unset DSV41_PPL DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH \
      DSV41_CPU_EXPERTS DSV41_CPU_THREADS DSV41_ATTN_THREADS DSV41_NO_MT \
      DSV41_EXPERT_SPLIT DSV41_OLD_GEN 2>/dev/null || true
timeout -k 5 "${RUN_TIMEOUT:-1800}" "$EXE" "${GSQ[@]}" "$@" > "$LOG" 2>&1
RC=$?
echo "rc=$RC log=$LOG"
grep -a "STAGE\] pos=" "$LOG" | tail -4
grep -a "平均每 token" "$LOG" | tail -1
grep -a "解码文本" "$LOG" | tail -1
exit "$RC"
