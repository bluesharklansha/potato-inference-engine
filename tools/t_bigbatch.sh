#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='2048'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
export DSV41_VERIFY_PREFILL_BATCH="${NB:-1024}"
export DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1' DSV41_PF_TRACE='1'
unset DSV41_PPL_IDS DSV41_PPL DSV41_NO_CED DSV41_AB_ORDER DSV41_CPU_EXPERTS 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }
echo "=== n=${NB:-1024} 一个 batch（max_seq=2048）==="
timeout -k 5 3000 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/bigbatch.log 2>&1
echo "  rc=$?"
grep -a "PREFILL-BATCH" /tmp/bigbatch.log | tail -2 | sed 's/^/  /'
grep -a "PF\] layer .*/40" /tmp/bigbatch.log | sed 's/.*40 *//; s/ ms.*//' \
  | awk '{s+=$1;n++; if($1>mx)mx=$1} END {printf "  %d 层 合计 %.0f ms 平均 %.1f ms/层 最大 %.0f\n", n, s, s/n, mx}'
grep -aiE "out of memory|OOM|失败|error" /tmp/bigbatch.log | tail -3 | sed 's/^/  /'
