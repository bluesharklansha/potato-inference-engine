#!/usr/bin/env bash
# warm_prof.sh -- 热态（WARM_UP=1）跑一次 ops e2e + ES/POOL 剖析
set -u
cd "/f/DSH工作区/推理引擎-ops"
LOCK=tools/ops/gpu_lock.sh
bash "$LOCK" acquire ops "warm_prof" || exit 3
trap 'bash "$LOCK" release ops >/dev/null 2>&1' EXIT
bash tools/gpu_clean.sh --quiet || { echo dirty; exit 3; }
EXE=${EXE:-/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_e2e_test.exe}
M=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_STAGE_PROF=1
export DSV41_ES_PROF=1 DSV41_POOL_STATS=1
export DSV41_WARM_UP=1 DSV41_WARM_MAX_GIB="${WARM_GIB:-180}"
unset DSV41_PPL DSV41_PPL_IDS DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 \
      DSV41_ATTN_BATCH DSV41_CPU_EXPERTS DSV41_CPU_THREADS DSV41_ATTN_THREADS 2>/dev/null || true
timeout -k 5 900 "$EXE" "${M[@]}" --gen "${GEN:-4}" > /tmp/ops-warm-prof.log 2>&1
echo "rc=$?"
grep -a "预热\] 完成" /tmp/ops-warm-prof.log | tail -1
grep -a "\[ES2\]" /tmp/ops-warm-prof.log | tail -3
grep -a "\[ES\]" /tmp/ops-warm-prof.log | tail -3
grep -a "POOL" /tmp/ops-warm-prof.log | tail -12
grep -a "STAGE\] pos=" /tmp/ops-warm-prof.log | tail -4
grep -a "解码文本" /tmp/ops-warm-prof.log | tail -1
