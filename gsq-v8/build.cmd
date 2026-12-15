@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
if not defined HIP_PATH if defined ROCM_PATH set "HIP_PATH=%ROCM_PATH%"
if not defined HIP_PATH (echo Set HIP_PATH to compatible ROCm 10.2 SDK & exit /b 1)
set "SDK=%HIP_PATH%"
set "ROCM_PATH=%SDK%"
set "HIP_PLATFORM=amd"
if not defined STRATA_DEPS set "STRATA_DEPS=%ROOT%\local-deps"
if not exist "%STRATA_DEPS%\llama.cpp\gguf-py" (echo Run fetch-deps.ps1 first & exit /b 1)
if not exist "%STRATA_DEPS%\rocWMMA\library\include" (echo Missing rocWMMA & exit /b 1)
if not defined VST set "VST=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
if not exist "%VST%\VC\Auxiliary\Build\vcvars64.bat" (echo Set VST to Visual Studio 2022 installation directory & exit /b 1)
call "%VST%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "PATH=%VST%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VST%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%SDK%\bin;%SDK%\lib\llvm\bin;%PATH%"
cmake -G Ninja -S "%ROOT%" -B "%ROOT%\build-win" -DCMAKE_BUILD_TYPE=Release -DSTRATA_GGML_DIR="%STRATA_DEPS%\llama.cpp" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_C_COMPILER="%SDK%\lib\llvm\bin\clang.exe" -DCMAKE_CXX_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" -DCMAKE_HIP_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" -DCMAKE_HIP_COMPILER_ROCM_ROOT="%SDK%" -DCMAKE_PREFIX_PATH="%SDK%" "-DCMAKE_HIP_FLAGS=--rocm-path=%SDK% --rocm-device-lib-path=%SDK%/lib/llvm/amdgcn/bitcode" -DSTRATA_ROCWMMA_INCLUDE_DIR="%STRATA_DEPS%\rocWMMA\library\include"
if errorlevel 1 exit /b 1
if "%~1"=="configure" exit /b 0
cmake --build "%ROOT%\build-win" --target strata native_expert_parity hip_prefill_fused_iq native_expert_bench --parallel 4
if errorlevel 1 exit /b 1
cmake -G Ninja -S "%ROOT%\tools\vision" -B "%ROOT%\build-vision" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="%STRATA_DEPS%\llama.cpp" -DSTRATA_PORTABLE=ON -DSTRATA_VISION_HIP=OFF
if errorlevel 1 exit /b 1
cmake --build "%ROOT%\build-vision" --target strata-vision --parallel 4
exit /b %errorlevel%
