@echo off
setlocal
set "UV_PYTHON_INSTALL_DIR=%~dp0..\tools\python"
set "UV_CACHE_DIR=%~dp0..\.cache\uv"
set "WARP_CACHE_PATH=%~dp0..\.cache\warp"
set "PYTHONNOUSERSITE=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
"%~dp0..\tools\uv-0.13.6\uv.exe" run --locked --no-dev %*
exit /b %errorlevel%
