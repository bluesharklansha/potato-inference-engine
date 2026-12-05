#!/usr/bin/env bash
# 3 lane 基线：GPU0（x16）+ 2 条 CPU lane。卡1 归用户，不碰。
set -u
cd "$(dirname "$0")/.." || exit 1
LOG="${LOG:-/tmp/base3.log}"
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS="${CARD:-0}"   # 计算/常驻专家所在卡
# 关键：必须同时关掉「常驻权重挑高带宽卡」的默认行为，
# 否则即使 GPUS 只给了一张卡，常驻权重仍会被放到另一张上。
export DSV41_RESIDENT_GPU='1'
export DSV41_TEMP='0'
export DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS="${CPU_EXPERTS:-1}"
export DSV41_CPU_THREADS='8'
# 单卡 8 GiB：池不能吃满，否则 attention/S1/DevBuf 会 OOM
export DSV41_RESIDENT_MB="${POOL_MB:-4500}"
export DSV41_VERIFY_PREFILL_BATCH='4'
export DSV41_ENABLE_S2='1'
export DSV41_PF_TRACE='1'
unset DSV41_AB_ORDER DSV41_UNION_MICRO DSV41_UNION_MICRO_ALL DSV41_MOE_AB 2>/dev/null || true

echo "3 lane 基线（GPU0 + 2 CPU lane） 日志=$LOG"
bash tools/safe_run.sh "$LOG" -- timeout -k 5 "${RUN_TIMEOUT:-1800}" "$EXE" "${MODELS[@]}" --gen 1
echo
echo "=== lane 数确认 ==="
grep -a "CPULANE" "$LOG" | head -2 | sed 's/^/  /'
grep -a "LANE\]" "$LOG" | head -4 | sed 's/^/  /'
echo
echo "=== 每层耗时（前 3 / 后 3）==="
grep -a "layer .*/40" "$LOG" | head -3 | sed 's/^/  /'
echo "  ..."
grep -a "layer .*/40" "$LOG" | tail -3 | sed 's/^/  /'
echo
echo "=== 结果 ==="
grep -a "PREFILL-BATCH" "$LOG" | head -1 | sed 's/^/  /'
grep -a "结束 pid=" "$LOG" | tail -1 | sed 's/^/  /'
echo "=== 错误 ==="
grep -aicE "H2D 失败|illegal|分配失败|超槽" "$LOG" || true
