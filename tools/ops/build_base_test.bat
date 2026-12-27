@echo off
rem Build a target in the baseline out-of-source build dir (commit 92a38d2)
setlocal
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cmake --build "C:\Users\Bge\AppData\Local\Temp\dsv41build-base" --target %*
