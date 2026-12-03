@echo off
REM ===========================================================================
REM build.cmd —— 一键构建与自检
REM
REM 工作区在 UNC 路径上，CMD 不支持 UNC 作当前目录，
REM 所以先把源码复制到本地临时目录再编译。
REM ===========================================================================
setlocal

set SRC=F:\DSH工作区\推理引擎\cpp
set TMPB=%LOCALAPPDATA%\Temp\dsv41build
set VCVARS=D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat

if not exist "%VCVARS%" (
    echo [ERROR] vcvars64.bat not found: %VCVARS%
    echo         请确认 D:\VS\BuildTools 存在且完整。
    exit /b 1
)

echo [1/3] 同步源码到 %TMPB%
if exist "%TMPB%" rmdir /s /q "%TMPB%"
mkdir "%TMPB%"
xcopy /e /i /q /y "%SRC%\*" "%TMPB%\" >nul
if errorlevel 1 (
    echo [ERROR] 复制失败
    exit /b 1
)

echo [2/3] 配置与编译
cd /d "%TMPB%"
call "%VCVARS%" >nul 2>&1
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build build
if errorlevel 1 exit /b 1

echo.
echo [3/3] 自检
build\dsv41_test.exe
if errorlevel 1 (
    echo [FAIL] 自检未通过
    exit /b 1
)

echo.
echo === 构建与自检完成 ===
echo 可行性验证: build\dsv41_verify.exe --quant UD-IQ1_S
endlocal
