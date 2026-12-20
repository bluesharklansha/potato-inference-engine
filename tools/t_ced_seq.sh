#!/usr/bin/env bash
# 三方差分：A(批量) vs B(7+1 混用) vs C(全逐 token)
# 若 A≈C  -> 分块本身没问题，B 的差异说明 decoder 需要逐位置（非 CED）
# 若 A≠C  -> 存在既有的分块不一致，B 的差异不可用于判定 CED
set -u
cd "$(dirname "$0")/.." || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
NB="${NB:-8}"
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS='0' DSV41_VERIFY_PREFILL_BATCH="$NB"
unset DSV41_ATTN_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE DSV41_CED_PROBE DSV41_VERIFY_SEQ 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

echo "=== C：全部逐 token（DSV41_VERIFY_SEQ=1）==="
bash tools/safe_run.sh /tmp/ced_C.log -- env DSV41_VERIFY_SEQ=1 timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
grep -a "PREFILL-BATCH" /tmp/ced_C.log | sed 's/^/  /'

echo
echo "=== 三方 head8 对比 ==="
cd /f/DSH工作区/推理引擎 && python tools/ced_three.py
