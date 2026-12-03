#!/usr/bin/env bash
# 自检：1) bash 可用 2) 显卡可查 3) 看门狗能正常收尾
set -u
cd "$(dirname "$0")/.." || exit 1
echo "=== 环境 ==="
echo "bash    : $(bash --version | head -1)"
echo "pwd     : $(pwd)"
echo "repo    : $(git log --oneline -1 2>/dev/null || echo '非 git 仓库')"
echo "树状态  : $(git status --short 2>/dev/null | wc -l) 个改动"
echo
echo "=== 显卡现状 ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total \
             --format=csv,noheader
else
  echo "nvidia-smi 不在 PATH 里"
fi
echo
echo "=== 残留进程 ==="
tasklist //FI "IMAGENAME eq dsv41_e2e_test.exe" 2>/dev/null | tail -3
echo
echo "=== 看门狗自检（跑 8 秒的 sleep，看它能不能正常收尾）==="
bash tools/gpu_watch.sh --warmup 3 --idle 20 --interval 2 --log /tmp/wd_selftest.log -- sleep 8
echo "[selftest] 看门狗退出码=$?"
