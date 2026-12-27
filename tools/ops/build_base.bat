@echo off
rem Build baseline (commit 92a38d2) in a private out-of-source build dir
setlocal
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if not exist "C:\Users\Bge\AppData\Local\Temp\dsv41build-base\build.ninja" (
  cmake -S "C:\Users\Bge\AppData\Local\Temp\ops-base-wt\cpp" -B "C:\Users\Bge\AppData\Local\Temp\dsv41build-base" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  if errorlevel 1 exit /b 1
)
cmake --build "C:\Users\Bge\AppData\Local\Temp\dsv41build-base" --target dsv41_e2e_test
