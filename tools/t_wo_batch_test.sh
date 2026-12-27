#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
LOCK=tools/gpu_lock.sh
bash $LOCK acquire main "n=200 wo-batch test" || exit 3
trap 'bash $LOCK release main' EXIT
NB=200 bash tools/t_afp.sh > /tmp/wo_test_out.txt 2>&1
echo "=== AFP (tail 3) ==="
grep -a "AFP\]" /tmp/afp200.log | tail -3
echo "=== PREFILL-BATCH ==="
grep -a "mode=batch" /tmp/afp200.log | tail -1
