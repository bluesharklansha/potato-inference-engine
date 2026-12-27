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
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_WARM_UP='1' DSV41_WARM_MAX_GIB='200'

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== A) decode：gen 8（GSQ 热态）==="
( unset DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_PF_TRACE \
        DSV41_PPL_IDS DSV41_PPL DSV41_NO_CED DSV41_CPU_EXPERTS 2>/dev/null || true
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 8 > /tmp/spd_decode.log 2>&1 )
grep -a "平均每 token" /tmp/spd_decode.log | tail -1 | sed 's/^/  /'
grep -a "解码文本" /tmp/spd_decode.log | tail -1 | sed 's/^/  /'

echo
echo "=== B) prefill：n=16（S2+S3，CED 不触发因为 n<128）==="
( export DSV41_VERIFY_PREFILL_BATCH='16' DSV41_ENABLE_S2='1' DSV41_ATTN_BATCH='1'
  export DSV41_PF_TRACE='1'
  unset DSV41_PPL_IDS DSV41_PPL DSV41_NO_CED 2>/dev/null || true
  timeout -k 5 1800 "$EXE" "${GSQ[@]}" --gen 1 > /tmp/spd_pf16.log 2>&1 )
grep -a "PREFILL-BATCH" /tmp/spd_pf16.log | tail -1 | sed 's/^/  /'
grep -a "PF\] layer .*/40" /tmp/spd_pf16.log | sed 's/.*40 *//; s/ ms.*//' \
  | awk '{s+=$1;n++; if($1>mx)mx=$1} END {printf "  %d 层 合计 %.0f ms 平均 %.1f ms/层 最大 %.0f\n", n, s, s/n, mx}'
