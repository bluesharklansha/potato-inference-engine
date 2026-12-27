#!/usr/bin/env bash
set -u
cd /f/DSH工作区/推理引擎 || exit 1
LOCK=tools/gpu_lock.sh
bash $LOCK wait main 1800 || exit 3
trap 'bash $LOCK release main' EXIT

EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
GSQ=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'
unset DSV41_PPL_IDS DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH \
      DSV41_PF_SEG DSV41_ES_PROF DSV41_PF_ATTN_PROF DSV41_PF_TRACE DSV41_CPU_EXPERTS 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== 1) decode --gen 8（GSQ 热态）==="
DSV41_STAGE_PROF=1 timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 8 > /tmp/bench_fast_dec.log 2>&1
grep -a "平均每 token\|解码文本" /tmp/bench_fast_dec.log | tail -2 | sed 's/^/  /'
grep -a "STAGE\] pos=" /tmp/bench_fast_dec.log | tail -1 | sed 's/^/  /'
grep -a "STAGE\] pos=" /tmp/bench_fast_dec.log | tail -1 -A 8 | sed 's/^/  /' | head -12

echo
echo "=== 2) prefill n=16（S2+S3）==="
( export DSV41_VERIFY_PREFILL_BATCH='16' DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
  export DSV41_PF_ATTN_PROF='1'
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/bench_fast_pf16.log 2>&1 )
grep -a "mode=batch" /tmp/bench_fast_pf16.log | tail -1 | sed 's/^/  /'
grep -a "AFP\]" /tmp/bench_fast_pf16.log | tail -2 | sed 's/^/  /'

echo
echo "=== 3) prefill n=200（S2+S3，CED on）==="
( export DSV41_MAX_SEQ='2048' DSV41_VERIFY_PREFILL_BATCH='200'
  export DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1' DSV41_PF_SEG='1'
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/bench_fast_pf200.log 2>&1 )
grep -a "mode=batch" /tmp/bench_fast_pf200.log | tail -1 | sed 's/^/  /'
grep -a "PFSEG\]" /tmp/bench_fast_pf200.log | tail -2 | sed 's/^/  /'
grep -a "PFSEG\]" /tmp/bench_fast_pf200.log | sed 's/.*L[0-9]* *\([0-9.]*\) ms.*/\1/' | \
  awk '{s+=$1;n++} END {if(n>0) printf "  40 层合计 %.0f ms 平均 %.1f ms/层\n", s, s/n}'

echo
echo "=== 4) PPL（GSQ 511 id）==="
( export DSV41_PPL_IDS='docs/ppl-zh.txt.ids'
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 0 > /tmp/bench_fast_ppl.log 2>&1 )
grep -a "PPL\] token=" /tmp/bench_fast_ppl.log | tail -1 | sed 's/^/  /'
grep -a "PPL\] 速度" /tmp/bench_fast_ppl.log | tail -1 | sed 's/^/  /'
