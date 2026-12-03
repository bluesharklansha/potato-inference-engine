#!/usr/bin/env bash
# pipe_ab.sh -- 自包含 A/B 运行器（空载门禁 + 稳态口径 + 交替判定）
#
# 用法: bash pipe_ab.sh <A配置> <B配置> [轮数] [gen]
#   配置格式 "K=V;K2=V2"，空串表示全默认
#
# 判据（用户指定）：交替各 N 次，逐对比较；任意一对反向 -> UNDETERMINED；
#                   全部同向 -> 取该方向。
#
# 稳态口径：取最后一个 "[STAGE] pos=N 总计 X ms" 的 X，不用整轮平均
#           （整轮平均会把冷启的几个 token 算进去）。
set -u

BUILD="/c/Users/Bge/AppData/Local/Temp/dsv41build"
EXE="$BUILD/build/dsv41_e2e_test.exe"
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin:$PATH"

CFG_A="${1:-}"
CFG_B="${2:-}"
RUNS="${3:-3}"
GEN="${4:-16}"

MODELS=(
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf"
  "D:/dsv41-gsq/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf"
  "E:/dsv41/ud-iq1s/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf"
)

OUT="${TMPDIR:-/tmp}/pipe_out.txt"
ERR="${TMPDIR:-/tmp}/pipe_err.txt"

# ---------- 空载门禁 ----------
check_idle() {
    local busy=""
    if tasklist 2>/dev/null | grep -qiE 'dsv41_(e2e_test|verify|test)'; then
        busy="residual dsv41 process"
    fi
    local g
    g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | awk '$1+0 > 10 {c++} END {print c+0}')
    if [ "${g:-0}" -gt 0 ]; then busy="$busy GPU util>10%"; fi
    if [ -n "$busy" ]; then
        echo "!! NOT IDLE:$busy  -> 先杀残留进程"
        return 1
    fi
    echo "=== idle check: OK ==="
    return 0
}

# ---------- 配置 ----------
ALL_KEYS="DSV41_GPUS DSV41_TEMP DSV41_MAX_SEQ DSV41_STAGE_PROF \
DSV41_PULL_GPU DSV41_CPU_EXPERTS DSV41_PULL_CPU DSV41_PREFETCH \
DSV41_PREFETCH_SLOTS DSV41_PREFETCH_EXPERTS"

apply_cfg() {
    local spec="$1" kv k v
    for k in $ALL_KEYS; do unset "$k" 2>/dev/null || true; done
    export DSV41_GPUS=0,1
    export DSV41_TEMP=0
    export DSV41_MAX_SEQ=512
    export DSV41_STAGE_PROF=1
    local IFS=';'
    for kv in $spec; do
        [ -z "$kv" ] && continue
        case "$kv" in *=*) ;; *) continue ;; esac
        k="${kv%%=*}"; v="${kv#*=}"
        [ -n "$v" ] && export "$k=$v"
    done
    unset IFS
}

# ---------- 跑一次，输出 "秒" ----------
run_one() {
    local spec="$1"
    apply_cfg "$spec"
    : > "$OUT"; : > "$ERR"
    "$EXE" "${MODELS[@]}" --gen "$GEN" > "$OUT" 2> "$ERR"
    local ms
    ms=$(grep -E '\[STAGE\] pos=' "$ERR" 2>/dev/null | tail -1 \
         | sed -n 's/.*总计[[:space:]]*\([0-9.]*\)[[:space:]]*ms.*/\1/p')
    if [ -z "${ms:-}" ]; then echo "NA"; return; fi
    awk -v v="$ms" 'BEGIN{printf "%.4f", v/1000.0}'
}

check_idle || exit 3

echo "=== 交替 A/B: 各 $RUNS 次, --gen $GEN ==="
echo "  A: ${CFG_A:-<默认>}"
echo "  B: ${CFG_B:-<默认>}"
echo ""

DIRS=(); SECA=(); SECB=()
i=1
while [ "$i" -le "$RUNS" ]; do
    sa=$(run_one "$CFG_A")
    sb=$(run_one "$CFG_B")
    printf '  round %d:  A %-8s   B %-8s\n' "$i" "$sa" "$sb"
    if [ "$sa" = "NA" ] || [ "$sb" = "NA" ]; then
        DIRS+=("crash")
    else
        SECA+=("$sa"); SECB+=("$sb")
        if awk "BEGIN{exit !($sb < $sa)}"; then DIRS+=("B_faster")
        elif awk "BEGIN{exit !($sb > $sa)}"; then DIRS+=("A_faster")
        else DIRS+=("tie"); fi
    fi
    i=$((i + 1))
done

echo ""
echo "  pairwise: ${DIRS[*]}"
n_uniq=$(printf '%s\n' "${DIRS[@]}" | sort -u | wc -l | tr -d ' ')
VERDICT="UNDETERMINED"
if [ "$n_uniq" -eq 1 ]; then
    case "${DIRS[0]}" in
        B_faster) VERDICT="B_WINS" ;;
        A_faster) VERDICT="A_WINS" ;;
        tie)      VERDICT="TIE" ;;
        crash)    VERDICT="BROKEN" ;;
    esac
fi

med() {
    if [ $# -eq 0 ]; then echo "NA"; return; fi
    printf '%s\n' "$@" | sort -g | awk '{a[NR]=$1} END{
        if (NR % 2) print a[(NR+1)/2]; else printf "%.4f\n", (a[NR/2]+a[NR/2+1])/2 }'
}
medA=$(med "${SECA[@]:-}")
medB=$(med "${SECB[@]:-}")
echo ""
echo "=== 结论 ==="
echo "  A 中位 $medA s"
echo "  B 中位 $medB s"
if [ "$medA" != "NA" ] && [ "$medB" != "NA" ]; then
    awk -v a="$medA" -v b="$medB" 'BEGIN{ if(a>0) printf "  中位差 %+.1f%%\n", 100.0*(b-a)/a }'
fi
case "$VERDICT" in
    B_WINS) echo "  RESULT: B 更快（全部同向）" ;;
    A_WINS) echo "  RESULT: A 更快（全部同向）" ;;
    TIE)    echo "  RESULT: 持平" ;;
    BROKEN) echo "  RESULT: 有一侧失败" ;;
    *)      echo "  RESULT: UNDETERMINED（有相反的一对，噪声 > 效应）" ;;
esac
