#!/usr/bin/env bash
# 用 .bat 文件编译，避免 cmd //c 的引号转义把命令吞掉
set -u
SRC="$(cd "$(dirname "$0")/../cpp" && pwd)"
BUILD_WIN='C:\Users\Bge\AppData\Local\Temp\dsv41build'
BUILD_U='/tmp/dsv41build'
BAT_U='/tmp/build_e2e.bat'
BAT_W='C:\Users\Bge\AppData\Local\Temp\build_e2e.bat'

if [ ! -d "$BUILD_U" ]; then echo "构建目录不存在: $BUILD_WIN"; exit 4; fi

echo "=== 同步 ==="
for f in src/transformer.cpp src/moe_forward.cpp src/engram_forward.cpp \
         tools/test_e2e.cpp include/moe_forward.hpp include/transformer.hpp; do
  [ -f "$SRC/$f" ] || { echo "跳过（不存在）: $f"; continue; }
  cp -v "$SRC/$f" "$BUILD_U/$f" && touch "$BUILD_U/$f"
done

cat > "$BAT_U" <<'EOF'
@echo off
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d "C:\Users\Bge\AppData\Local\Temp\dsv41build"
cmake --build build --target dsv41_e2e_test
EOF

echo
echo "=== 编译 ==="
LOG='/tmp/build_e2e.log'
cmd //c "$BAT_W" > "$LOG" 2>&1
RC=$?
echo "退出码: $RC  （日志 $LOG，$(wc -l < "$LOG") 行）"
grep -aE "error C|FAILED|ninja: build stopped" "$LOG" | head -8 | sed 's/^/  /'
echo "  --- tail ---"
tail -4 "$LOG" | sed 's/^/  /'
exit $RC
