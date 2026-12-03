#!/usr/bin/env bash
# 加字段后必须全量重编，否则旧对象文件的 MoeWorkspace 布局和新头文件不一致
set -u
cd "$(dirname "$0")/.." || exit 1
BUILD_U=/tmp/dsv41build
BUILD_WIN='C:\Users\Bge\AppData\Local\Temp\dsv41build'
SRC="$(cd "$(dirname "$0")/../cpp" && pwd)"

echo "=== 同步源码 ==="
cp -a "$SRC/." "$BUILD_U/" 2>/dev/null || true
echo "=== 触碰所有源文件（强制全量重编）==="
find "$BUILD_U/src" "$BUILD_U/tools" "$BUILD_U/include" -type f \
     \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cu' -o -name '*.cuh' \) \
     -exec touch {} + 2>/dev/null
echo "  touched: $(find "$BUILD_U/src" "$BUILD_U/tools" -name '*.cpp' | wc -l) 个 cpp"

cat > /tmp/build_all.bat <<'EOF'
@echo off
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d "C:\Users\Bge\AppData\Local\Temp\dsv41build"
cmake --build build --target dsv41_e2e_test
EOF

echo "=== 全量重编 ==="
cmd //c 'C:\Users\Bge\AppData\Local\Temp\build_all.bat' > /tmp/build_all.log 2>&1
echo "退出码: $?"
grep -aE "error C|FAILED|ninja: build stopped" /tmp/build_all.log | head -6
tail -2 /tmp/build_all.log
