#!/usr/bin/env bash
# es_ablate.sh -- expert_stream 分项消融（跳过 H2D / 跳过 GEMV / 分项计时）
set -u
cd "/f/DSH工作区/推理引擎-ops"
LOCK=tools/ops/gpu_lock.sh
bash "$LOCK" acquire ops "es_ablate2" || exit 3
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
      DSV41_ES_NO_H2D DSV41_ES_NO_GEMV DSV41_ES_PROF 2>/dev/null || true
run() { # $1=tag [VAR=VAL ...]
  local tag="$1"; shift
  ( for kv in "$@"; do export "$kv"; done
    timeout -k 5 300 "$EXE" "${M[@]}" --gen "${GEN:-4}" ) > "/tmp/ops-es2-$tag.log" 2>&1
  local rc=$?
  local s=$(grep -a "STAGE\] pos=" "/tmp/ops-es2-$tag.log" | tail -1 | sed 's/.*总计 //')
  local e=$(grep -a "experts " "/tmp/ops-es2-$tag.log" | tail -1 | sed 's/.*experts //;s/ glue.*//')
  local avg=$(grep -a "平均每 token" "/tmp/ops-es2-$tag.log" | tail -1 | sed 's/.*每 token //')
  local es=$(grep -a "\[ES2\]" "/tmp/ops-es2-$tag.log" | tail -1)
  echo "[$tag] rc=$rc last_tot=${s:-?} last_experts=${e:-?} avg=${avg:-?}"
  [ -n "$es" ] && echo "    $es"
}
run normal
run noh2d DSV41_ES_NO_H2D=1
run nogemv DSV41_ES_NO_GEMV=1
run prof DSV41_ES_PROF=1
