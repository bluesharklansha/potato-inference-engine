#!/usr/bin/env bash
# sync_ops.sh -- sync ops repo cpp/ into the private build tree (dsv41build-ops)
# usage: sync_ops.sh [file ...]   (no args = all sources + headers + CMakeLists)
set -u
SRC="/f/DSH工作区/推理引擎-ops/cpp"
DST="/c/Users/Bge/AppData/Local/Temp/dsv41build-ops"
[ -d "$DST" ] || { echo "missing build dir $DST"; exit 4; }
if [ $# -eq 0 ]; then
  (cd "$SRC" && tar cf - --exclude=build .) | (cd "$DST" && tar xf -)
else
  for f in "$@"; do
    [ -f "$SRC/$f" ] || { echo "skip missing: $f"; continue; }
    mkdir -p "$DST/$(dirname "$f")"
    cp -p "$SRC/$f" "$DST/$f" && touch "$DST/$f"
  done
fi
