@echo off
REM ===========================================================================
REM build.cmd —— 一键构建与自检
REM
REM 为什么先复制到本地再编：
REM   工作区可能在 UNC 路径上（\\nas\...），CMD 不支持 UNC 作为当前目录，
REM   而 ninja / nvcc 都会把当前目录当工作目录。
REM
REM 工具链探测顺序：
REM   1) VCVARS_OVERRIDE 环境变量（显式指定，优先级最高）
REM   2) vswhere.exe（VS 官方查询器，能找到任意安装位置）
REM   3) 常见安装路径
REM   都不行就打印候选并退出 —— 不再假设 D:\VS\BuildTools。
REM ===========================================================================
setlocal enabledelayedexpansion

set SRC=%~dp0
REM 构建目录：默认 %LOCALAPPDATA%\Temp\dsv41build。
REM 这个目录每次都会被整个删掉重建 —— 所以：
REM   * 同时有多个 clone / 正在测速时，用 PIE_BUILD_DIR 指到各自独立的目录；
REM   * 删不掉（别的进程在用）就中止，绝不在半删状态下继续编译。
if defined PIE_BUILD_DIR (
    set TMPB=%PIE_BUILD_DIR%
) else (
    set TMPB=%LOCALAPPDATA%\Temp\pie-build
)
set BUILDGEN=Ninja

REM ---- 1. 找 vcvars64.bat ---------------------------------------------------
set VCVARS=
if defined VCVARS_OVERRIDE if exist "%VCVARS_OVERRIDE%" set "VCVARS=%VCVARS_OVERRIDE%"

if not defined VCVARS (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        set "VSOUT=%TEMP%\pie_vswhere.txt"
        "!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "!VSOUT!" 2>nul
        for /f "usebackq delims=" %%i in ("!VSOUT!") do (
            if not defined VCVARS if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
        )
        del /q "!VSOUT!" >nul 2>&1
    )
)

if not defined VCVARS (
    for %%p in (
        "D:\VS\BuildTools"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Professional"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Community"
        "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools"
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools"
    ) do (
        if not defined VCVARS if exist "%%~p\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%~p\VC\Auxiliary\Build\vcvars64.bat"
    )
)

if not defined VCVARS goto :err_no_vcvars

echo [0/3] 工具链: !VCVARS!

REM ---- 2. 同步源码 ----------------------------------------------------------
echo [1/3] 同步源码到 %TMPB%
if exist "%TMPB%" (
    rmdir /s /q "%TMPB%" 2>nul
    REM 删不干净 = 有别的进程在用（比如另一个编译/测速），直接中止。
    REM 半删状态下继续编译会得到"源码缺文件"这种极难排查的错误。
    if exist "%TMPB%" goto :err_builddir_busy
)
mkdir "%TMPB%" 2>nul
if not exist "%TMPB%" goto :err_builddir_busy
xcopy /e /i /q /y "%SRC%\*" "%TMPB%\" >nul
if errorlevel 1 (
    echo [ERROR] 复制失败（源: %SRC%）
    exit /b 1
)
REM 必须扔掉旧构建目录：带绝对路径的 CMakeCache.txt 拷过来会让配置直接失败。
REM xcopy 没有排除目录的选项（那 /XD 是 robocopy 的），所以拷完再删。
if exist "%TMPB%\build" rmdir /s /q "%TMPB%\build"

REM ---- 3. 配置与编译 --------------------------------------------------------
echo [2/3] 配置与编译
cd /d "%TMPB%"
call "!VCVARS!" >nul 2>&1

set CMAKE_ARGS=-B build -G %BUILDGEN% -DCMAKE_BUILD_TYPE=Release
if defined DSV41_CUDA_ARCH set CMAKE_ARGS=%CMAKE_ARGS% -DDSV41_CUDA_ARCH=%DSV41_CUDA_ARCH%
if defined DSV41_WITH_CUDA set CMAKE_ARGS=%CMAKE_ARGS% -DDSV41_WITH_CUDA=%DSV41_WITH_CUDA%
if defined CMAKE_EXTRA_ARGS set CMAKE_ARGS=%CMAKE_ARGS% %CMAKE_EXTRA_ARGS%

echo        cmake %CMAKE_ARGS%
cmake %CMAKE_ARGS%
if errorlevel 1 (
    echo [ERROR] 配置失败 —— 先看上面 PIE: 开头的行（架构 / CUDA 版本）
    exit /b 1
)

cmake --build build --config Release
if errorlevel 1 (
    echo [ERROR] 编译失败
    exit /b 1
)

REM ---- 4. 自检（纯逻辑，不需要模型，不占 GPU）-------------------------------
echo.
echo [3/3] 自检
build\dsv41_test.exe
if errorlevel 1 (
    echo [FAIL] 自检未通过
    exit /b 1
)

echo.
echo === 构建与自检完成 ===
echo 产物目录: %TMPB%\build
echo 可行性验证（不需要模型）: build\dsv41_verify.exe --quant UD-IQ1_S
endlocal
exit /b 0

:err_no_vcvars
echo [ERROR] 找不到 vcvars64.bat —— 需要 Visual Studio 2022 Build Tools 的「使用 C++ 的桌面开发」工作负载。
echo.
echo   已尝试 vswhere.exe 自动查询，以及这些常见路径：
echo     D:\VS\BuildTools
echo     %%ProgramFiles%%\Microsoft Visual Studio\2022\Enterprise  ^|  Professional  ^|  Community  ^|  BuildTools
echo     %%ProgramFiles(x86)%%\Microsoft Visual Studio\2022\BuildTools
echo     %%ProgramFiles(x86)%%\Microsoft Visual Studio\2019\BuildTools
echo.
echo   装好后重试；或 set VCVARS_OVERRIDE=完整路径 显式指定。
echo   参考 docs/BUILD_ENV.md
endlocal
exit /b 1

:err_builddir_busy
echo [ERROR] 无法清空构建目录: %TMPB%
echo.
echo   删除失败 —— 通常是有别的进程正在用这个目录
echo   （另一个 build.cmd 在跑、或 ninja / cl.exe / 正在运行的 exe 还占着文件）。
echo.
echo   处理办法：
echo     1. 等那边的编译/测试结束，再重试；
echo     2. 或者指定独立目录：set PIE_BUILD_DIR=%%LOCALAPPDATA%%\Temp\pie-build-myclone
echo.
echo   **不要在目录被占用时继续编译** —— 半删状态会报"源码缺文件"这类假错误。
endlocal
exit /b 1
