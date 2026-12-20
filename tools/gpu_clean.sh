#!/usr/bin/env bash
# gpu_clean.sh —— 测试前的「**我们要用的那几张卡**是否干净」前置检查
#
# 判定口径（按用户修正）：
#   * 只看 DSV41_GPUS 指定的卡（默认 0,1）。**别的卡上跑什么都不管** ——
#     游戏可能挂在核显或另一张卡上，只要不在我们要用的卡上就不影响测速。
#   * 在我们的卡上：
#       - 另一个推理引擎（ollama/lmstudio/llama/vllm/别的 dsv41/pie_server）-> 阻断
#       - 游戏占着卡（>= 512 MiB）-> 阻断（占用很小只提醒）
#       - 任何非白名单进程占 >= 1 GiB -> 阻断
#       - QQ/微信/浏览器/桌面合成器 -> 忽略（影响小）
#   * 我们的卡已用显存 >= 1.5 GiB（不管是谁）-> 阻断（会挤占常驻池配额）
#
# 用法：gpu_clean.sh [--quiet]     退出码 0 干净 / 1 有阻断 / 2 无 nvidia-smi
set -u

QUIET=0
[ "${1:-}" = "--quiet" ] && QUIET=1
say() { [ "$QUIET" -eq 1 ] || printf '%s\n' "$*"; }

command -v nvidia-smi >/dev/null 2>&1 || { say "[CLEAN] 没有 nvidia-smi"; exit 2; }

GPUS="${DSV41_GPUS:-0,1}"
GPUS="${GPUS// /}"
IFS=',' read -r -a IDX <<< "$GPUS"

declare -A UUID2IDX
while IFS=',' read -r idx uuid; do
  idx=$(echo "$idx" | tr -d ' '); uuid=$(echo "$uuid" | tr -d ' ')
  UUID2IDX["$uuid"]=$idx
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null)

say "=== 我们要用的卡（DSV41_GPUS=$GPUS）==="
BLOCKED=0
declare -A OURS
for i in "${IDX[@]}"; do
  OURS["$i"]=1
  line=$(nvidia-smi --id="$i" --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
                     --format=csv,noheader,nounits 2>/dev/null | head -1)
  IFS=',' read -r a name used total util <<< "$line"
  used=$(echo "${used:-0}" | tr -d ' '); total=$(echo "${total:-0}" | tr -d ' ')
  util=$(echo "${util:-0}" | tr -d ' ')
  pct=0; [ "${total:-0}" -gt 0 ] && pct=$((100 * used / total))
  printf '  卡%-2s %-18s %5s / %-5s MiB (%2s%%)  util %s%%\n' \
    "$i" "$(echo "$name" | sed 's/^ *//')" "$used" "$total" "$pct" "$util"
  if [ "${used:-0}" -ge 1536 ]; then
    say "      ^ 已用显存 >= 1.5 GiB，会挤占常驻池配额"
    BLOCKED=1
  fi
done

say ""
say "=== 占我们的卡的进程 ==="

is_harmless() {
  case "$1" in
    *QQ.exe*|*WeChat*|*Weixin*|*chrome*|*msedge*|*firefox*|*dwm.exe*|*explorer.exe*|\
    *nvcontainer*|*NVIDIA*|*ApplicationFrameHost*|*SearchHost*|*ShellExperienceHost*|\
    *Code.exe*|*devenv*|*WindowsTerminal*|*conhost*|*bash.exe*|*pwsh*|*python.exe*|\
    *nvidia-smi*) return 0 ;;
  esac
  return 1
}
is_engine() {
  case "$1" in
    *ollama*|*lmstudio*|*LMStudio*|*llama*|*vllm*|*kobold*|*text-generation*|\
    *dsv41*|*pie_server*|*stable-diffusion*|*comfy*|*whisper*|*torch*) return 0 ;;
  esac
  return 1
}
is_game() {
  case "$1" in
    *steam*|*Steam*|*EpicGames*|*Battle.net*|*Riot*|*Genshin*|*YuanShen*|*StarRail*|\
    *Honkai*|*Wuthering*|*Cyberpunk*|*eldenring*|*GTA*|*cs2*|*valorant*|*Minecraft*|\
    *UnrealEditor*|*javaw*) return 0 ;;
  esac
  return 1
}

TMP=$(mktemp)
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
           --format=csv,noheader 2>/dev/null | tr -d '\r' > "$TMP"

COUNT=0
while IFS=',' read -r uuid pid pname mem; do
  uuid=$(echo "$uuid" | tr -d ' ')
  pid=$(echo "$pid" | tr -d ' ')
  pname=$(echo "$pname" | sed 's/^ *//')
  mem=$(echo "$mem" | tr -d ' ')
  gidx="${UUID2IDX[$uuid]:-?}"

  if [ -z "${OURS[$gidx]:-}" ]; then
    say "  卡$gidx  pid $pid  $pname  -> 不在我们要用的卡上，忽略"
    continue
  fi

  memv=0
  case "$mem" in ''|*[!0-9]*) memv=0 ;; *) memv=$mem ;; esac
  COUNT=$((COUNT + 1))

  if is_engine "$pname"; then
    printf '  卡%s  pid %-7s %-28s %6s MiB  !! 阻断：另一个推理引擎\n' "$gidx" "$pid" "$pname" "$memv"
    BLOCKED=1
  elif is_game "$pname"; then
    if [ "$memv" -lt 512 ]; then
      printf '  卡%s  pid %-7s %-28s %6s MiB  可疑（游戏，但占用很小）\n' "$gidx" "$pid" "$pname" "$memv"
    else
      printf '  卡%s  pid %-7s %-28s %6s MiB  !! 阻断：游戏占着卡\n' "$gidx" "$pid" "$pname" "$memv"
      BLOCKED=1
    fi
  elif is_harmless "$pname"; then
    printf '  卡%s  pid %-7s %-28s %6s MiB  忽略（影响小）\n' "$gidx" "$pid" "$pname" "$memv"
  elif [ "$memv" -ge 1024 ]; then
    printf '  卡%s  pid %-7s %-28s %6s MiB  !! 阻断：未知进程占显存\n' "$gidx" "$pid" "$pname" "$memv"
    BLOCKED=1
  else
    printf '  卡%s  pid %-7s %-28s %6s MiB  可疑但占用小\n' "$gidx" "$pid" "$pname" "$memv"
  fi
done < "$TMP"
rm -f "$TMP"

[ "$COUNT" -eq 0 ] && say "  （我们的卡上没有任何计算进程）"

say ""
if [ "$BLOCKED" -ne 0 ]; then
  say "[CLEAN] **不干净** —— 我们的卡上有阻断项，数字不可与基线比较。"
  exit 1
fi
say "[CLEAN] 干净（我们的卡上没有别的推理引擎/大占用进程）"
exit 0
