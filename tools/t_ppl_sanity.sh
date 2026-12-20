#!/usr/bin/env bash
# 判别 PPL 1500 是「模型坏」还是「测量/输入问题」：
#   重复序列 / 递增序列 / 随机序列 三种极端输入。
# 任何正常 LM 都应该在重复/递增上给出极低 PPL（上下文里就能学会模式）。
set -u
cd /f/DSH工作区/推理引擎 || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512' DSV41_CPU_EXPERTS='0'
unset DSV41_PPL DSV41_VERIFY_PREFILL_BATCH DSV41_ENABLE_S2 DSV41_ATTN_BATCH DSV41_CED_KV 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净"; exit 3; }

# 三种 id 序列，各 65 个（跑 64 步 ≈ 2 分钟）
python - <<'PY'
import random
random.seed(7)
open(r'C:\Users\Bge\AppData\Local\Temp\rep.ids','w').write(' '.join(['100']*65))
open(r'C:\Users\Bge\AppData\Local\Temp\asc.ids','w').write(' '.join(str(100+i) for i in range(65)))
open(r'C:\Users\Bge\AppData\Local\Temp\rnd.ids','w').write(' '.join(str(random.randint(100,100000)) for _ in range(65)))
PY

run_one() {   # $1=ids 文件  $2=标签  $3=是否预热
  local ids="$1" lbl="$2"
  echo "=== $lbl ==="
  if [ "${3:-0}" = "1" ]; then
    DSV41_PPL_IDS="$ids" bash tools/safe_run.sh /tmp/ppl_$2.log \
      -- timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
  else
    DSV41_PPL_IDS="$ids" timeout -k 5 1800 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/ppl_$lbl.log 2>&1
  fi
  grep -a "PPL\] token=" "/tmp/ppl_$lbl.log" | sed 's/^/  /'
}

T="$(cygpath -u "${LOCALAPPDATA}")/Temp"
run_one "$T/rep.ids" rep 1
run_one "$T/asc.ids" asc 0
run_one "$T/rnd.ids" rnd 0
