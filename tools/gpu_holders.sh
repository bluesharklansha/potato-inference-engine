#!/usr/bin/env bash
# 查 GPU1 上那 349MiB 到底是谁占的（用户说的「无负载显存占用」）
set -u
echo "=== 每张卡的计算进程 ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
           --format=csv,noheader
echo
echo "=== UUID 对照 ==="
nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader
echo
echo "=== 这些 pid 还活着吗 ==="
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
  if [ -d "/proc/$pid" ]; then
    echo "  pid=$pid 存活 : $(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-110)"
  else
    echo "  pid=$pid 已消失（僵尸 GPU 上下文）"
  fi
done
echo
echo "=== Windows 侧同 pid 的进程 ==="
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
  tasklist //FI "PID eq $pid" 2>/dev/null | tail -2 | head -1
done
