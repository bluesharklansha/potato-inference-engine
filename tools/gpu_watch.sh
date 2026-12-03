#!/usr/bin/env bash
# gpu_watch.sh -- 给长跑推理任务加「无负载但吃满显存」检测器
#
# ============================ 判定逻辑 ============================
# 用户定义的真卡死：**显存占用超过 3/4，但温度低、风扇不转**。
#
# 只盯 utilization 会误判 —— 有些 kernel 把 SM 占满但 nvidia-smi 的
# util 读数仍然接近 0（采样窗口错位 / MPS / 长时间单 kernel）。
# 所以「是否真在算」用三个**物理后果**交叉验证，任一成立就算在算：
#
#   1. util  > --util   (默认 3%)      驱动自己统计的忙闲
#   2. temp >= --temp   (默认 50°C)    真在算一定发热
#   3. fan  >= --fan    (默认 50%)     风扇曲线 >50°C 拉满 ->
#                                      温度可能被压住但风扇狂转 = 高负载
#
# 三个都低 且 显存 >= --mem-pct(75%) 且 持续 --idle 秒  ->  告警
#
# 显存不到 3/4 的「空转」不算卡死（可能只是在读盘/加载），只记心跳。
#
# ============================ 行为约定 ============================
#   * **绝不杀进程**（用户要求：不停）
#   * 判定卡死后：写告警到日志 + alarm 文件，然后**退出前台**
#     （子进程用 nohup 留在后台继续跑，日志继续写）
#   * 退出码：0/子进程码 = 正常结束，3 = 检测到卡死，4 = 参数错误
# ==================================================================

set -u

WARMUP=120       # 宽限：前多少秒不判（模型加载是磁盘活，GPU 本来就闲）
IDLE=60          # 连续满足「无负载」多少秒才判
TEMP_HOT=50      # 温度达到这个值 = 在算
FAN_HOT=50       # 风扇达到这个百分比 = 在算
UTIL_MAX=3       # 利用率高于这个 = 在算
MEM_PCT_MIN=75   # 显存占用达到总容量的百分之几才判「吃满显存」
INTERVAL=5       # 采样间隔
GPUS=""
LOG=""
ALARM=""
STATUS=0
QUIET=0

while [ $# -gt 0 ]; do
  case "$1" in
    --warmup)   WARMUP="${2:?}";     shift 2 ;;
    --idle)     IDLE="${2:?}";       shift 2 ;;
    --temp)     TEMP_HOT="${2:?}";   shift 2 ;;
    --fan)      FAN_HOT="${2:?}";    shift 2 ;;
    --util)     UTIL_MAX="${2:?}";   shift 2 ;;
    --mem-pct)  MEM_PCT_MIN="${2:?}"; shift 2 ;;
    --interval) INTERVAL="${2:?}";   shift 2 ;;
    --gpus)     GPUS="${2:?}";       shift 2 ;;
    --log)      LOG="${2:?}";        shift 2 ;;
    --alarm)    ALARM="${2:?}";      shift 2 ;;
    --quiet)    QUIET=1;             shift ;;
    --status)   STATUS=1;            shift ;;
    --help|-h)  sed -n '2,40p' "$0"; exit 0 ;;
    --)         shift; break ;;
    *)          break ;;
  esac
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "gpu_watch: nvidia-smi 不可用" >&2
  exit 4
fi

# ---- 采样：idx,temp,util,mem_used,mem_total,fan ----
sample() {
  local q="index,temperature.gpu,utilization.gpu,memory.used,memory.total,fan.speed"
  if [ -n "$GPUS" ]; then
    nvidia-smi --id="$GPUS" --query-gpu="$q" --format=csv,noheader,nounits 2>/dev/null
  else
    nvidia-smi --query-gpu="$q" --format=csv,noheader,nounits 2>/dev/null
  fi
}

# 把 " 33.60" 这种清洗成整数；[N/A] -> 0
# 注意：nvidia-smi 在 Windows 下输出是 CRLF，最后一个字段会带 \r，
# 不剥掉的话 "36\r" 过不了纯数字校验，风扇会被误读成 0（踩过）。
num() {
  local v
  v=$(printf '%s' "$1" | tr -d ' \r')
  v=${v%%.*}
  case "$v" in ''|*[!0-9]*) v=0 ;; esac
  printf '%s' "$v"
}

# 汇总一次采样，输出: MAX_T MAX_U MEM USED TOTAL FAN
summarize() {
  local snap max_t=0 max_u=0 mem=0 tot=0 max_f=0
  snap=$(sample)
  [ -z "$snap" ] && { echo "0 0 0 0 0"; return; }
  while IFS=',' read -r idx t u m mt f; do
    t=$(num "$t"); u=$(num "$u"); m=$(num "$m"); mt=$(num "$mt"); f=$(num "$f")
    [ "$t" -gt "$max_t" ] && max_t=$t
    [ "$u" -gt "$max_u" ] && max_u=$u
    [ "$f" -gt "$max_f" ] && max_f=$f
    mem=$((mem + m)); tot=$((tot + mt))
  done <<< "$snap"
  echo "$max_t $max_u $mem $tot $max_f"
}

# 是否「真在算」：util / 温度 / 风扇 任一成立
is_busy() {
  local t=$1 u=$2 f=$3
  [ "$u" -gt "$UTIL_MAX" ] && return 0
  [ "$t" -ge "$TEMP_HOT" ] && return 0
  [ "$f" -ge "$FAN_HOT" ] && return 0
  return 1
}

# ---- --status：一次性体检 ----
if [ "$STATUS" -eq 1 ]; then
  echo "idx  temp  util  fan   mem_used/total(pct)   判定"
  sample | while IFS=',' read -r idx t u m mt f; do
    t=$(num "$t"); u=$(num "$u"); m=$(num "$m"); mt=$(num "$mt"); f=$(num "$f")
    pct=0; [ "$mt" -gt 0 ] && pct=$((100 * m / mt))
    if is_busy "$t" "$u" "$f"; then
      verdict="在算"
    elif [ "$pct" -ge "$MEM_PCT_MIN" ]; then
      verdict="!! 吃满显存但不干活（${pct}%）"
    else
      verdict="空闲"
    fi
    printf '%-3s  %3s°C  %3s%%  %3s%%  %5s/%-5s (%2s%%)    %s\n' \
      "$idx" "$t" "$u" "$f" "$m" "$mt" "$pct" "$verdict"
  done
  exit 0
fi

if [ $# -eq 0 ]; then
  echo "gpu_watch: 缺少要运行的命令（用 -- 分隔）" >&2
  exit 4
fi

[ -z "$LOG" ] && LOG="${TMPDIR:-/tmp}/gpu_watch_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$LOG")" 2>/dev/null || true
: > "$LOG"
[ -z "$ALARM" ] && ALARM="${LOG%.log}.alarm"

say() { printf '%s\n' "$*"; printf '%s\n' "$*" >> "$LOG"; }

# 只用 nohup，不要 setsid：setsid 会 fork 一层，$! 是那个立刻退出的壳进程
nohup "$@" >> "$LOG" 2>&1 &
CHILD=$!

say "=================================================================="
say "[WATCHDOG] 已启动 pid=$CHILD"
say "[WATCHDOG] 命令  : $*"
say "[WATCHDOG] 日志  : $LOG"
say "[WATCHDOG] 判定  : 显存 >= ${MEM_PCT_MIN}% 且 (util<=${UTIL_MAX}% 且 temp<${TEMP_HOT}°C 且 fan<${FAN_HOT}%)"
say "[WATCHDOG]         连续 ${IDLE}s -> 告警（不杀进程，只退出前台）"
say "=================================================================="

START=$(date +%s); IDLE_ACC=0; LAST_BEAT=0
PEAK_T=0; PEAK_U=0; PEAK_F=0; PEAK_MEM_PCT=0

while kill -0 "$CHILD" 2>/dev/null; do
  sleep "$INTERVAL"
  kill -0 "$CHILD" 2>/dev/null || break

  NOW=$(date +%s); ELAPSED=$((NOW - START))
  read -r MT MU MEM TOT MF <<< "$(summarize)"
  PCT=0; [ "$TOT" -gt 0 ] && PCT=$((100 * MEM / TOT))

  [ "$MT" -gt "$PEAK_T" ] && PEAK_T=$MT
  [ "$MU" -gt "$PEAK_U" ] && PEAK_U=$MU
  [ "$MF" -gt "$PEAK_F" ] && PEAK_F=$MF
  [ "$PCT" -gt "$PEAK_MEM_PCT" ] && PEAK_MEM_PCT=$PCT

  if is_busy "$MT" "$MU" "$MF"; then
    IDLE_ACC=0
  else
    IDLE_ACC=$((IDLE_ACC + INTERVAL))
  fi

  if [ $((ELAPSED - LAST_BEAT)) -ge 30 ]; then
    printf '%s\n' "[WATCHDOG] t=${ELAPSED}s  温度 ${MT}°C  风扇 ${MF}%  利用率 ${MU}%  显存 ${PCT}% (${MEM}/${TOT}MiB)  空转累计 ${IDLE_ACC}s" \
      | tee -a "$LOG"
    LAST_BEAT=$ELAPSED
  fi

  if [ "$ELAPSED" -ge "$WARMUP" ] && [ "$IDLE_ACC" -ge "$IDLE" ] && [ "$PCT" -ge "$MEM_PCT_MIN" ]; then
    say ""
    say "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    say "[WATCHDOG] *** 告警：吃满显存但不干活 ***"
    say "[WATCHDOG]   已运行 ${ELAPSED}s，连续 ${IDLE_ACC}s 满足条件"
    say "[WATCHDOG]   显存 ${PCT}%（${MEM}/${TOT}MiB，阈值 ${MEM_PCT_MIN}%）"
    say "[WATCHDOG]   三个负载指标全低：温度 ${MT}°C(<${TEMP_HOT}) 风扇 ${MF}%(<${FAN_HOT}) 利用率 ${MU}%(<=${UTIL_MAX})"
    say "[WATCHDOG]   -> 显存占着但没有任何物理负载，符合卡死特征"
    say "[WATCHDOG]   进程 pid=$CHILD **没有被杀**，仍在后台"
    say "[WATCHDOG]   日志：$LOG"
    say "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    {
      printf 'STUCK pid=%s elapsed=%s idle=%s mem_pct=%s mem=%sMiB temp=%sC util=%s%% fan=%s%%\n' \
        "$CHILD" "$ELAPSED" "$IDLE_ACC" "$PCT" "$MEM" "$MT" "$MU" "$MF"
      printf 'cmd=%s\n' "$*"
    } > "$ALARM"
    say "[WATCHDOG] 告警已写入 $ALARM"
    say "[WATCHDOG] 退出前台。看进度： tail -f $LOG   杀它： kill $CHILD"
    exit 3
  fi
done

wait "$CHILD" 2>/dev/null; RC=$?
TOTAL=$(( $(date +%s) - START ))
say "=================================================================="
say "[WATCHDOG] 结束 pid=$CHILD 退出码=$RC 总耗时=${TOTAL}s"
say "[WATCHDOG] 全程峰值：温度 ${PEAK_T}°C  风扇 ${PEAK_F}%  利用率 ${PEAK_U}%  显存 ${PEAK_MEM_PCT}%"
if [ "$PEAK_U" -le "$UTIL_MAX" ] && [ "$PEAK_T" -lt "$TEMP_HOT" ] && [ "$PEAK_F" -lt "$FAN_HOT" ]; then
  say "[WATCHDOG] 注意：全程三个负载指标都没起来 —— 这段负载可能根本没用上 GPU"
fi
# 进程退出了，显存该还回来
sleep 3
read -r _ _ LEFT LTOT _ <<< "$(summarize)"
LPCT=0; [ "$LTOT" -gt 0 ] && LPCT=$((100 * LEFT / LTOT))
say "[WATCHDOG] 退出后显存：${LEFT}/${LTOT}MiB (${LPCT}%)"
if [ "$LPCT" -ge "$MEM_PCT_MIN" ]; then
  say "[WATCHDOG] *** 告警：进程已退出但显存仍占 ${LPCT}% ***"
  printf 'VRAM_NOT_RELEASED after_exit mem_pct=%s mem=%sMiB\n' "$LPCT" "$LEFT" >> "$ALARM"
fi
say "[WATCHDOG] 日志：$LOG"
say "=================================================================="
exit "$RC"
