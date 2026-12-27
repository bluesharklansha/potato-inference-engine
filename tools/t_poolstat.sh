#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
echo "=== 构建 ==="
bash tools/build_e2e.sh > /tmp/b_poolstat.log 2>&1
echo "  rc=$?"
grep -a "error C" /tmp/b_poolstat.log | head -3 | sed 's/^/  /'
tail -2 /tmp/b_poolstat.log | sed 's/^/  /'

EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
export DSV41_POOL_STATS='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH \
      DSV41_CED_KV DSV41_AB_LAYERS_DIR DSV41_CPU_EXPERTS 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 4 > /tmp/poolstat_run.log 2>&1
echo "  rc=$?"
echo "=== POOLSTATS ==="
grep -a -A12 "POOLSTATS" /tmp/poolstat_run.log | head -30 | sed 's/^/  /'
echo "=== 平均 ==="
grep -a "平均每 token" /tmp/poolstat_run.log | tail -1 | sed 's/^/  /'
