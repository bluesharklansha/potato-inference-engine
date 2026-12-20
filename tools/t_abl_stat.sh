#!/usr/bin/env bash
# 同进程做不到（reset 会释放缓冲），改用统计法：
#   同一路径连跑两次 -> 得到"运行间噪声"
#   跨路径差值若远大于噪声 -> 差异真实存在
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
ROOT="$(cygpath -u "${LOCALAPPDATA}")/Temp/abl"
rm -rf "$ROOT"; mkdir -p "$ROOT"/{a1,a2,c1,c2}

export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS='0' DSV41_VERIFY_PREFILL_BATCH='8'
unset DSV41_ATTN_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE DSV41_CED_PROBE DSV41_VERIFY_SEQ 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

run_pair() {   # $1=dir  $2=label  $3=seq?
  local d="$1" lbl="$2" seq="$3"
  local i
  for i in 1 2; do
    local dd="$ROOT/$d"
    [ "$i" = "2" ] && dd="$ROOT/$d"   # 同名会覆盖；下面改成独立目录
  done
}

# 4 次运行，各自独立目录
for spec in "a1:" "a2:" "c1:1" "c2:1"; do
  d="${spec%%:*}"; s="${spec##*:}"
  echo "=== 跑 $d ${s:+（逐 token）} ==="
  if [ -n "$s" ]; then
    DSV41_AB_LAYERS_DIR="$ROOT/$d" DSV41_VERIFY_SEQ=1 \
      timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > "/tmp/abl_$d.log" 2>&1
  else
    DSV41_AB_LAYERS_DIR="$ROOT/$d" \
      timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > "/tmp/abl_$d.log" 2>&1
  fi
  grep -a "PREFILL-BATCH" "/tmp/abl_$d.log" | head -1 | sed 's/^/  /'
done

echo
echo "=== 逐层：噪声(A1 vs A2) vs 信号(A1 vs C1) ==="
cd /f/DSH工作区/推理引擎 && python tools/abl_stat.py
