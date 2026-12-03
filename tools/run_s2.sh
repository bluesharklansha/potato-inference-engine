#!/usr/bin/env bash
# 开 S2 并集路径跑一次，看它是「跑通」还是「给出可诊断的错误」
set -u
cd "$(dirname "$0")/.." || exit 1

NB="${1:-4}"
S2_TIMEOUT="${S2_TIMEOUT:-300}"   # 秒；超时由 timeout 强制结束，避免留孤儿
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
LOG="/tmp/pf_s2.log"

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
export DSV41_VERIFY_PREFILL_BATCH="$NB"
export DSV41_PF_TRACE='1'
export DSV41_ENABLE_S2='1'

echo "S2 并集路径 nb=$NB 日志=$LOG"
# 用 timeout 兜底：gpu_watch 里子进程是 nohup 出去的，job_kill 只杀外壳不杀它，
# 之前因此留下孤儿进程抢 GPU、污染了一整轮测量。
bash tools/gpu_watch.sh --warmup 900 --idle 180 --temp 50 \
     --log "$LOG" -- timeout -k 5 "$S2_TIMEOUT" "$EXE" "${MODELS[@]}" --gen 1
RC=$?
echo "退出码: $RC"
echo
echo "=== S2 相关 ==="
grep -a "S2\]" "$LOG" | head -5
echo "=== 并集回退提示 ==="
grep -a "并集不可用" "$LOG" | head -3
echo "=== PREFILL-BATCH ==="
grep -a "PREFILL-BATCH" "$LOG" | head -2
echo "=== [PF] 层进度（最后 6 条）==="
grep -a "PF\] layer" "$LOG" | tail -6
echo "=== 错误 ==="
grep -aiE "illegal|失败|error|cuda" "$LOG" | head -6
