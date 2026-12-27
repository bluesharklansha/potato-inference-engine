@echo off
rem Build the ops copy of the engine (own build dir; never touches the main workspace build)
setlocal
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if not exist "C:\Users\Bge\AppData\Local\Temp\dsv41build-ops\build\build.ninja" (
  cmake -S "C:\Users\Bge\AppData\Local\Temp\dsv41build-ops" -B "C:\Users\Bge\AppData\Local\Temp\dsv41build-ops\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  if errorlevel 1 exit /b 1
)
cmake --build "C:\Users\Bge\AppData\Local\Temp\dsv41build-ops\build" --target %*
