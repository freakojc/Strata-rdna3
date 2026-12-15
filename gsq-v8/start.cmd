@echo off
setlocal
set "PYTHONUTF8=1"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u "%~dp0launch.py" %*
exit /b %errorlevel%
