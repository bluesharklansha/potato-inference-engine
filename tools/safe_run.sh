#!/usr/bin/env bash
# safe_run.sh —— 带内存闸门的推理启动器
#
# 血的教训（2026-12-02）：
#   这台机器 256 GB 物理内存、**没有开页面文件**。对 UD 那套 217 GiB 张量
#   开 DSV41_WARM_UP=1，预热会把 mmap 的页全部实化，可用内存被吃到 397 MB，
#   差一点就是系统级内存耗尽。引擎本身对预热没有任何容量检查，所以闸门
#   必须加在启动这一侧。
#
# 用法：
#   safe_run.sh <日志> -- <exe> <模型...> [--gen N]
#   环境变量：
#     SAFE_WARM_UP=1    允许预热（默认允许，但会被闸门否决）
#     SAFE_MIN_FREE_MB  预热后至少还要留多少可用内存（默认 2048 = 2 GB）
#     SAFE_MAX_FRAC     模型大小最多占物理内存的比例（默认 60%）
set -u

LOG="${1:?用法: safe_run.sh <日志> -- <exe> ...}"
shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "没有要运行的命令"; exit 4; }

WARM=0
[ "${SAFE_WARM_UP:-1}" != "0" ] && WARM=1
MIN_FREE_MB="${SAFE_MIN_FREE_MB:-2048}"
MAX_FRAC="${SAFE_MAX_FRAC:-60}"

# 模型总大小（只统计 .gguf 参数）
total=0
for a in "$@"; do
  case "$a" in
    *.gguf)
      if [ -f "$a" ]; then
        sz=$(stat -c %s "$a" 2>/dev/null || echo 0)
        total=$(( total + sz ))
      fi ;;
  esac
done
total_gib=$(( total / 1073741824 ))

mem_total_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null)
mem_avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
# cygwin 的 /proc/meminfo 只有 MemFree，没有 MemAvailable，兜底用 MemFree。
# 两个都读不到时保持 0 —— 那样闸门会拒绝预热（安全侧）。
[ -z "${mem_avail_kb:-}" ] && mem_avail_kb=$(awk '/MemFree/ {print $2}' /proc/meminfo 2>/dev/null)
mem_total_mb=$(( ${mem_total_kb:-0} / 1024 ))
mem_avail_mb=$(( ${mem_avail_kb:-0} / 1024 ))
model_mb=$(( total / 1048576 ))
frac=$(( mem_total_mb > 0 ? model_mb * 100 / mem_total_mb : 100 ))

echo "[闸门] 模型 ${total_gib} GiB（${model_mb} MB，占物理内存 ${frac}%）"
echo "[闸门] 物理 ${mem_total_mb} MB，当前可用 ${mem_avail_mb} MB，预热最少留 ${MIN_FREE_MB} MB"

# 按 L1~L6 分层：能装多少装多少，装到只剩 MIN_FREE_MB 就停。
# 不再用「模型占物理内存比例」否决 —— 这台机器本来就是靠分层跑的，
# 模型比内存大是常态（L1~L4 装得下的部分，剩下的落 L5 磁盘）。
WARM_CAP_GIB=0
if [ "$WARM" -eq 1 ]; then
  # engram 表有自己的缓存（占 DSV41_ENGRAM_CACHE_GIB 这么多内存），
  # 预热上限必须把它扣掉，否则两者叠加会把内存吃穿。
  ENG_GIB="${DSV41_ENGRAM_CACHE_GIB:-0}"
  eng_mb=$(awk -v g="$ENG_GIB" 'BEGIN {printf "%d", g * 1024}')
  cap_mb=$(( mem_avail_mb - eng_mb - MIN_FREE_MB ))
  if [ "$eng_mb" -gt 0 ]; then
    echo "[闸门] engram 表缓存 ${ENG_GIB} GiB 已从预热配额里扣除"
  fi
  if [ "$cap_mb" -le 0 ]; then
    echo "[闸门] 可用内存 ${mem_avail_mb} MB 已不足余量 ${MIN_FREE_MB} MB，拒绝预热"
    WARM=0
  else
    WARM_CAP_GIB=$(awk -v m="$cap_mb" 'BEGIN {printf "%.2f", m / 1024}')
    echo "[闸门] 预热上限 ${WARM_CAP_GIB} GiB（可用 ${mem_avail_mb} MB − 余量 ${MIN_FREE_MB} MB）"
    echo "[闸门] 装到上限即停，剩下的留在 L5 磁盘"
  fi
fi

if [ "$WARM" -eq 1 ]; then
  export DSV41_WARM_UP=1
  export DSV41_WARM_MAX_GIB="$WARM_CAP_GIB"
  echo "[闸门] 预热开启（stop at ${WARM_CAP_GIB} GiB）"
else
  unset DSV41_WARM_UP
  unset DSV41_WARM_MAX_GIB
  echo "[闸门] 预热关闭"
fi

nohup "$@" >> "$LOG" 2>&1 &
echo "[闸门] pid=$!  日志=$LOG"
wait $!
echo "[闸门] 退出码: $?"
