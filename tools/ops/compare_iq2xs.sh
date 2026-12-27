#!/usr/bin/env bash
# compare_iq2xs.sh -- base vs ops dsv41_iq2xs_test alternating
set -u
BASE=/c/Users/Bge/AppData/Local/Temp/dsv41build-base/dsv41_iq2xs_test.exe
OPS=/c/Users/Bge/AppData/Local/Temp/dsv41build-ops/build/dsv41_iq2xs_test.exe
for arm in base ops ops base; do
  if [ "$arm" = base ]; then E="$BASE"; else E="$OPS"; fi
  echo "##### $arm"
  EXE="$E" bash /f/DSH工作区/推理引擎-ops/tools/ops/iq2xs_test.sh | \
    grep -aE '^===|GEMV L2|GEMV 耗时|passed'
done
