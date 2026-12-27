#!/usr/bin/env bash
# ============================================================================
# gpu_lock.sh —— 子 Agent / 主 Agent 之间的 GPU 软锁（**靠自觉遵守**）
# ============================================================================
#
# 为什么：两个 Agent 会同时跑 e2e -> 抢显存/PCIe -> 数字互相污染（已经发生）。
# 这是约定不是硬锁：不抢占、不 kill 别人的进程，只负责"说清楚现在谁在用"。
#
# 用法：
#   gpu_lock.sh acquire <owner> [note]    # 抢锁；已被别人持有 -> 退出码 3（不抢，等）
#   gpu_lock.sh release <owner>           # 释放（owner 不符则拒绝）
#   gpu_lock.sh status                    # 看当前状态（退出码 0=空闲, 3=被占）
#   gpu_lock.sh wait <owner> [timeout]    # 轮询等锁（默认 1800 秒）
#
# 约定：
#   * **跑任何 GPU 测试（>10 秒）前先 acquire，跑完立刻 release**。
#     只用 CPU 的构建/阅读/编辑不需要锁。
#   * 读代码、编译、写脚本不需要锁。
#   * 持有期间最长 1800 秒；超过认为过期，别人可以接管（会打印警告）。
#   * 锁文件 /tmp/dsv41_gpu.lock（所有人可见），内容是 `owner|pid|time|note`。
#
set -u

LOCK="${DSV41_GPU_LOCK:-/tmp/dsv41_gpu.lock}"
STALE=1800      # 秒；超过视为过期

now() { date +%s; }

read_lock() {
  [ -f "$LOCK" ] || return 1
  IFS='|' read -r o p t n < "$LOCK" || return 1
  [ -n "${o:-}" ] || return 1
  return 0
}

is_stale() {  # $1 = timestamp
  local age=$(( $(now) - $1 ))
  [ "$age" -gt "$STALE" ]
}

case "${1:-}" in
  acquire)
    OWNER="${2:?用法: gpu_lock.sh acquire <owner> [note]}"
    NOTE="${3:-}"
    if read_lock; then
      if [ "$o" = "$OWNER" ]; then
        echo "[gpu-lock] $OWNER 已经持有锁（刷新时间）"
      elif is_stale "$t"; then
        echo "[gpu-lock] 旧锁已过期（owner=$o，$(($(now)-t))s），接管"
      else
        echo "[gpu-lock] **GPU 被 $o 占用**（$(( $(now)-t ))s 前，note: $n）"
        echo "[gpu-lock] owner=$o pid=$p since=$(date -d @$t '+%H:%M:%S' 2>/dev/null || echo $t)"
        echo "[gpu-lock] 不要同时跑 GPU 测试；用 'gpu_lock.sh wait $OWNER' 等，或先做 CPU 活。"
        exit 3
      fi
    fi
    printf '%s|%s|%s|%s\n' "$OWNER" "$$" "$(now)" "$NOTE" > "$LOCK"
    echo "[gpu-lock] $OWNER 已持有 GPU（note: ${NOTE:-无}）"
    ;;
  release)
    OWNER="${2:?用法: gpu_lock.sh release <owner>}"
    if read_lock; then
      if [ "$o" = "$OWNER" ]; then
        rm -f "$LOCK"
        echo "[gpu-lock] $OWNER 已释放"
      else
        echo "[gpu-lock] 锁在 $o 手里，不是你（$OWNER）——不释放"
        exit 3
      fi
    else
      echo "[gpu-lock] 没有锁"
    fi
    ;;
  status)
    if read_lock; then
      echo "[gpu-lock] 被占用：owner=$o pid=$p note=${n:-无} 已 $(($(now)-t))s"
      exit 3
    else
      echo "[gpu-lock] 空闲"
      exit 0
    fi
    ;;
  wait)
    OWNER="${2:?用法: gpu_lock.sh wait <owner> [timeout_sec]}"
    TMO="${3:-1800}"
    end=$(( $(now) + TMO ))
    while :; do
      if ! read_lock || [ "$o" = "$OWNER" ] || is_stale "$t"; then
        printf '%s|%s|%s|%s\n' "$OWNER" "$$" "$(now)" "waited" > "$LOCK"
        echo "[gpu-lock] $OWNER 已取得 GPU（等了 $(( $(now) - (end - TMO) ))s）"
        exit 0
      fi
      [ "$(now)" -ge "$end" ] && { echo "[gpu-lock] 等锁超时（owner=$o）"; exit 3; }
      sleep 5
    done
    ;;
  *)
    echo "用法: gpu_lock.sh acquire <owner> [note] | release <owner> | status | wait <owner> [timeout]"
    exit 2
    ;;
esac
