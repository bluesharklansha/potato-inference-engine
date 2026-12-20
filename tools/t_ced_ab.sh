#!/usr/bin/env bash
# CED 判定：A（全 40 层 × n 位置）vs B（decoder 只看最后一个位置）
set -u
cd "$(dirname "$0")/.." || exit 1
EXE="$(cygpath -u "${LOCALAPPDATA}")/Temp/dsv41build/build/dsv41_e2e_test.exe"
MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
)
NB="${NB:-8}"
export DSV41_GPUS='0,1' DSV41_TEMP='0' DSV41_MAX_SEQ='512'
export DSV41_CPU_EXPERTS='0' DSV41_VERIFY_PREFILL_BATCH="$NB"
unset DSV41_ATTN_BATCH DSV41_ENABLE_S2 DSV41_PF_TRACE \
      DSV41_VERIFY_SEQ DSV41_CED_PROBE 2>/dev/null || true

bash tools/gpu_clean.sh --quiet || { echo "机器不干净，停止"; exit 3; }

echo "=== A：全部 40 层 × $NB 个位置 ==="
bash tools/safe_run.sh /tmp/ced_A.log -- timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 >/dev/null 2>&1
grep -a "PREFILL-BATCH" /tmp/ced_A.log | sed 's/^/  /'

echo
echo "=== B：decoder 只看最后一个位置 ==="
DSV41_CED_PROBE=1 timeout -k 5 1200 "$EXE" "${MODELS[@]}" --gen 1 > /tmp/ced_B.log 2>&1
grep -a "PREFILL-BATCH" /tmp/ced_B.log | sed 's/^/  /'

echo
echo "=== 对比 head8 ==="
python - <<'PY'
import re
def head(p):
    t = open(p, encoding='utf-8', errors='ignore').read()
    m = re.search(r'head8=([-\d.e+ ]+)', t)
    l = re.search(r'l2=([\d.e+]+) argmax=(-?\d+)', t)
    h = [float(x) for x in m.group(1).split()] if m else []
    return h, (l.group(1), l.group(2)) if l else ('?', '?')

ha, la = head('/tmp/ced_A.log')
hb, lb = head('/tmp/ced_B.log')
print(f'  A: l2={la[0]} argmax={la[1]}')
print(f'  B: l2={lb[0]} argmax={lb[1]}')
if ha and hb and len(ha) == len(hb):
    diffs = [abs(x - y) for x, y in zip(ha, hb)]
    scale = max(abs(x) for x in ha) or 1.0
    print(f'  逐元素最大绝对差: {max(diffs):.6e}')
    print(f'  相对（对 |max logit|={scale:.4f}）: {max(diffs)/scale:.3e}')
    print(f'  完全相同: {max(diffs) == 0.0}')
    print('  A head8:', ' '.join(f'{x:.6e}' for x in ha))
    print('  B head8:', ' '.join(f'{x:.6e}' for x in hb))
PY
