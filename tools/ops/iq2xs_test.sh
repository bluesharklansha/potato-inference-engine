#!/usr/bin/env bash
# iq2xs_test.sh -- run dsv41_iq2xs_test (GPU vs CPU reference) under gpu_lock
set -u
cd "/f/DSH工作区/推理引擎-ops"
LOCK=tools/ops/gpu_lock.sh
bash "$LOCK" wait ops 1800 || exit 3
trap 'bash "$LOCK" release ops >/dev/null 2>&1' EXIT
bash tools/gpu_clean.sh --quiet || { echo dirty; exit 3; }
EXE=${EXE:-/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_iq2xs_test.exe}
M=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
DSV41_TEST_GPU="${GPU:-0}" timeout -k 5 300 "$EXE" "${M[@]}" > /tmp/ops-iq2xs-test.log 2>&1
echo "rc=$?"
grep -aE "===|GEMV L2|逐位|GEMV 耗时|passed|failed|FAIL|err=" /tmp/ops-iq2xs-test.log | tail -40
