#!/usr/bin/env bash
# 确认 decode（单 token）主路径没被动过：跑常规 e2e，不看任何 batch 开关
set -u
cd "$(dirname "$0")/.." || exit 1

EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
LOG=/tmp/decode_regress.log
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf"
)
[ -x "$EXE" ] || { echo "找不到 exe"; exit 4; }

export DSV41_GPUS='0,1'
export DSV41_TEMP='0'
export DSV41_MAX_SEQ='512'
export DSV41_STAGE_PROF='1'
# 关键：不设 DSV41_VERIFY_PREFILL_BATCH / DSV41_ENABLE_S2 / DSV41_PF_TRACE
unset DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE 2>/dev/null || true

echo "decode 主路径回归（无任何 batch 开关）"
bash tools/gpu_watch.sh --warmup 900 --idle 240 --temp 50 \
     --log "$LOG" -- timeout -k 5 600 "$EXE" "${MODELS[@]}" --gen 8
RC=$?
echo "退出码: $RC"
echo
echo "=== passed / failed ==="
grep -a "passed" "$LOG" | tail -2 | sed 's/^/  /'
echo "=== 稳态 STAGE ==="
grep -a "STAGE\] pos=" "$LOG" | tail -3 | sed 's/^/  /'
echo "=== 平均每 token ==="
grep -a "平均每 token" "$LOG" | tail -2 | sed 's/^/  /'
echo "=== 有无 S2 / 并集 / engram 异常 ==="
grep -acE "S2\]|union|EASSERT|illegal" "$LOG" || true
