#!/usr/bin/env bash
# ab_test.sh -- alternating A/B verdict (noise-proof)
#
# Rule (user-specified):
#   Run the two configs ALTERNATELY, N times each (A,B,A,B,...), compare pairwise.
#   If ANY pair points the other way  -> UNDETERMINED.
#   If all pairs agree                -> take that direction.
#
# Usage:
#   bash ab_test.sh -e <exe> -g 12 -n 3 -A "<cfg>" -B "<cfg>" [-x "<extra>"] -- <model1> <model2> ...
#
#   <cfg> format: "NAME=VALUE;NAME2=VALUE2".  Empty VALUE clears the variable.
#   A may be "" (bash handles empty args fine, unlike powershell -File).
#
# Why bash and not PowerShell: PowerShell kept fighting us on this workspace
#   (-File cannot bind arrays; BOM-less UTF-8 read as GBK; $ expansion inside
#   here-strings). bash has none of those problems.

set -u

EXE=""
GEN=12
RUNS=3
CFG_A=""
CFG_B=""
EXTRA=""
MODELS=()

while [ $# -gt 0 ]; do
    case "$1" in
        -e) EXE="$2"; shift 2 ;;
        -g) GEN="$2"; shift 2 ;;
        -n) RUNS="$2"; shift 2 ;;
        -A) CFG_A="$2"; shift 2 ;;
        -B) CFG_B="$2"; shift 2 ;;
        -x) EXTRA="$2"; shift 2 ;;
        --) shift; while [ $# -gt 0 ]; do MODELS+=("$1"); shift; done ;;
        *)  echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$EXE" ] || [ ${#MODELS[@]} -eq 0 ]; then
    echo "usage: bash ab_test.sh -e <exe> -g 12 -n 3 -A '<cfg>' -B '<cfg>' -- <models...>" >&2
    exit 2
fi
if [ -z "$CFG_A" ] && [ -z "$CFG_B" ]; then
    echo "need at least one of -A / -B" >&2
    exit 2
fi

TMPDIR_LOCAL="${TMPDIR:-/tmp}"
OUT="$TMPDIR_LOCAL/ab_out.txt"
ERR="$TMPDIR_LOCAL/ab_err.txt"

# split "a=1;b=2" into lines
spec_keys() {
    local spec="$1" kv k
    local IFS=';'
    for kv in $spec; do
        [ -z "$kv" ] && continue
        k="${kv%%=*}"
        [ -n "$k" ] && printf '%s\n' "$k"
    done
}

# build the env prefix (unset everything mentioned, then apply the spec)
build_env() {
    local spec="$1" kv k v
    local IFS=';'
    ENVARGS=()
    {
        spec_keys "$CFG_A"
        spec_keys "$CFG_B"
        spec_keys "$EXTRA"
    } | sort -u | while read -r k; do
        [ -n "$k" ] && printf -- '-u\n%s\n' "$k"
    done > "$TMPDIR_LOCAL/ab_unsets.txt"
    while read -r line; do
        [ -n "$line" ] && ENVARGS+=("$line")
    done < "$TMPDIR_LOCAL/ab_unsets.txt"

    for kv in $EXTRA; do
        [ -z "$kv" ] && continue
        case "$kv" in *=*) ;; *) continue ;; esac
        k="${kv%%=*}"; v="${kv#*=}"
        [ -n "$v" ] && ENVARGS+=("$k=$v")
    done
    for kv in $spec; do
        [ -z "$kv" ] && continue
        case "$kv" in *=*) ;; *) continue ;; esac
        k="${kv%%=*}"; v="${kv#*=}"
        [ -n "$v" ] && ENVARGS+=("$k=$v")
    done
}

run_one() {   # $1=cfg  $2=tag  -> echoes "sec experts"
    local spec="$1" tag="$2"
    build_env "$spec"
    : > "$OUT"; : > "$ERR"
    env "${ENVARGS[@]}" "$EXE" "${MODELS[@]}" --gen "$GEN" > "$OUT" 2> "$ERR"

    # 稳态口径：取最后一个 "[STAGE] pos=N 总计 X ms" 的 X（每 token 毫秒）。
    # 不用「整轮平均每 token」—— 那会把冷启的几个 token 算进去。实测
    # pos=4..7 是 1483/1365/1325/1284 ms 还在下降，短轮根本没到稳态。
    local sec ex
    sec=$(grep -E '\[STAGE\] pos=' "$ERR" 2>/dev/null | tail -1 \
          | sed -n 's/.*总计[[:space:]]*\([0-9.]*\)[[:space:]]*ms.*/\1/p')
    if [ -n "${sec:-}" ]; then
        sec=$(awk -v v="$sec" 'BEGIN{printf "%.4f", v/1000.0}')
    fi
    # experts：取同一段 STAGE 之后那一行 moe 里的 experts
    ex=$(grep -E '\[STAGE\] pos=' "$ERR" 2>/dev/null | tail -1 | cut -d: -f1)
    if [ -n "${ex:-}" ]; then
        ex=$(sed -n "$((ex + 1))p" "$ERR" 2>/dev/null \
             | sed -n 's/.*experts[[:space:]]*\([0-9.]*\).*/\1/p')
    fi
    echo "${sec:-NA} ${ex:-NA}"
}

echo "=== alternating A/B: $RUNS rounds (A=baseline, B=variant) ==="
echo "  A: ${CFG_A:-<empty>}"
echo "  B: ${CFG_B:-<empty>}"
echo ""

declare -a DIRS=()
declare -a SECA=()
declare -a SECB=()
i=1
while [ "$i" -le "$RUNS" ]; do
    ra=$(run_one "$CFG_A" "A$i")
    rb=$(run_one "$CFG_B" "B$i")
    sa=${ra%% *}; ea=${ra##* }
    sb=${rb%% *}; eb=${rb##* }
    printf '  round %d:  A %-8s (experts %-8s)   B %-8s (experts %-8s)\n' \
        "$i" "$sa" "$ea" "$sb" "$eb"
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
uniq=$(printf '%s\n' "${DIRS[@]}" | sort -u | tr '\n' ' ')
echo "  pairwise: ${DIRS[*]}"
echo "  unique  : $uniq"

VERDICT="UNDETERMINED"
n_uniq=$(printf '%s\n' "${DIRS[@]}" | sort -u | wc -l | tr -d ' ')
if [ "$n_uniq" -eq 1 ]; then
    case "${DIRS[0]}" in
        B_faster) VERDICT="B_WINS" ;;
        A_faster) VERDICT="A_WINS" ;;
        tie)      VERDICT="TIE" ;;
        crash)    VERDICT="BROKEN" ;;
    esac
fi

median() {   # args: numbers
    if [ $# -eq 0 ]; then echo "NA"; return; fi
    printf '%s\n' "$@" | sort -g | awk '{a[NR]=$1} END{
        if (NR % 2) print a[(NR+1)/2];
        else printf "%.6f\n", (a[NR/2] + a[NR/2+1]) / 2
    }'
}

medA=$(median "${SECA[@]:-}")
medB=$(median "${SECB[@]:-}")

echo ""
echo "=== verdict ==="
echo "  A median $medA s"
echo "  B median $medB s"
if [ "$medA" != "NA" ] && [ "$medB" != "NA" ]; then
    awk -v a="$medA" -v b="$medB" 'BEGIN{ if (a>0) printf "  median delta %+.1f%%\n", 100.0*(b-a)/a }'
fi
case "$VERDICT" in
    B_WINS) echo "  RESULT: B wins (all $RUNS pairs agree)" ;;
    A_WINS) echo "  RESULT: A wins (all $RUNS pairs agree)" ;;
    TIE)    echo "  RESULT: tie" ;;
    BROKEN) echo "  RESULT: one side crashed/timed out" ;;
    *)      echo "  RESULT: UNDETERMINED (a pair disagreed -> noise exceeds effect)" ;;
esac
