#!/usr/bin/env bash
# gpu_clean.sh —— 测试前的「机器是否干净」前置检查
#
# 为什么需要：已经发生过两次，两个进程同时跑，两卡显存被占满
# （7984/8192 MiB），共享专家单层从 0.14 s 掉到 9~10 s，整批数据作废。
#
# 判定口径（按用户要求）：
#   * QQ / 微信 / 浏览器 / 桌面合成器 等 —— **忽略**（占用小，影响可忽略）
#   * 另一个推理引擎（ollama / lmstudio / llama.cpp / vllm / 别的 dsv41 / pie_server）
#     —— **阻断**（它就是我们自己这类负载，抢显存抢 PCIe）
#   * 游戏（尤其大型 3D）—— **阻断**
#   * 任何非白名单进程占着 >= 1 GiB 显存 —— **阻断**
#
# 用法：
#   gpu_clean.sh            # 人类可读报告
#   gpu_clean.sh --quiet    # 只给退出码（脚本里用）
#
# 退出码：0 = 干净，1 = 有阻断项，2 = 采不到 nvidia-smi
set -u

QUIET=0
[ "${1:-}" = "--quiet" ] && QUIET=1

say() { [ "$QUIET" -eq 1 ] || printf '%s\n' "$*"; }

if ! command -v nvidia-smi >/dev/null 2>&1; then
  say "[CLEAN] nvidia-smi 不可用，无法检查"
  exit 2
fi

# 显存概况
say "=== 显存 ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
           --format=csv,noheader,nounits 2>/dev/null |
while IFS=',' read -r idx name used total util; do
  used=$(echo "$used" | tr -d ' '); total=$(echo "$total" | tr -d ' '); util=$(echo "$util" | tr -d ' ')
  pct=0; [ "${total:-0}" -gt 0 ] && pct=$((100 * used / total))
  printf '  卡%-2s %-18s %5s / %-5s MiB (%2s%%)  util %s%%\n' \
    "$idx" "$(echo "$name" | sed 's/^ *//')" "$used" "$total" "$pct" "$util"
done

say ""
say "=== 占卡的进程 ==="

# 白名单：影响可忽略
is_harmless() {
  case "$1" in
    *QQ.exe*|*WeChat*|*Weixin*|*chrome*|*msedge*|*firefox*|*dwm.exe*|*explorer.exe*|\
    *nvcontainer*|*NVIDIA*|*ApplicationFrameHost*|*SearchHost*|*ShellExperienceHost*|\
    *Code.exe*|*devenv*|*WindowsTerminal*|*conhost*|*bash.exe*|*pwsh*|*python.exe*|\
    *nvidia-smi*) return 0 ;;
  esac
  return 1
}

# 推理引擎：必须阻断
is_engine() {
  case "$1" in
    *ollama*|*lmstudio*|*LMStudio*|*llama*|*vllm*|*kobold*|*text-generation*|\
    *dsv41*|*pie_server*|*PIE*|*stable-diffusion*|*comfy*|*whisper*|\
    *cuda*|*torch*) return 0 ;;
  esac
  return 1
}

# 游戏：必须阻断
is_game() {
  case "$1" in
    *steam*|*Steam*|*EpicGames*|*Battle.net*|*Riot*|*Genshin*|*YuanShen*|*StarRail*|\
    *Honkai*|*Wuthering*|*Cyberpunk*|*eldenring*|*GTA*|*cs2*|*valorant*|\
    *UnityCrashHandler*|*UnrealEditor*|*Minecraft*|*javaw*) return 0 ;;
  esac
  return 1
}

BLOCKED=0
TMP=$(mktemp)
nvidia-smi --query-compute-apps=pid,process_name,used_memory \
           --format=csv,noheader 2>/dev/null | tr -d '\r' > "$TMP"

if [ ! -s "$TMP" ]; then
  say "  （没有计算进程）"
else
  while IFS=',' read -r pid pname mem; do
    pid=$(echo "$pid" | tr -d ' ')
    pname=$(echo "$pname" | sed 's/^ *//')
    mem=$(echo "$mem" | tr -d ' ')
    # mem 可能是 [N/A]
    memv=0
    case "$mem" in ''|*[!0-9]*) memv=0 ;; *) memv=$mem ;; esac

    verdict="OK"
    if is_engine "$pname"; then
      verdict="!! 阻断：另一个推理引擎"
      BLOCKED=1
    elif is_game "$pname"; then
      verdict="!! 阻断：游戏"
      BLOCKED=1
    elif is_harmless "$pname"; then
      verdict="忽略（影响小）"
    elif [ "$memv" -ge 1024 ]; then
      verdict="!! 阻断：未知进程占了 ${memv} MiB"
      BLOCKED=1
    else
      verdict="可疑但占用小"
    fi
    printf '  pid %-7s %-28s %8s MiB   %s\n' "$pid" "$pname" "$memv" "$verdict"
  done < "$TMP"
fi
rm -f "$TMP"

say ""
if [ "$BLOCKED" -ne 0 ]; then
  say "[CLEAN] **不干净** —— 有阻断项（见上）。此时测出的数字不可与基线比较。"
  say "[CLEAN] 建议：等它跑完，或确认它不影响后显式跳过本检查。"
  exit 1
fi
say "[CLEAN] 干净（没有别的推理引擎/游戏在占卡）"
exit 0
