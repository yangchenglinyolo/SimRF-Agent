@echo off
setlocal
pushd "%~dp0" || exit /b 1
if defined RFDESIGNBENCH_HFSS_PYTHON (
    set "RF_RUNNER=%RFDESIGNBENCH_HFSS_PYTHON%"
) else if exist "%USERPROFILE%\aris-mcp\pyaedt-mcp-venv\python.exe" (
    set "RF_RUNNER=%USERPROFILE%\aris-mcp\pyaedt-mcp-venv\python.exe"
) else (
    set "RF_RUNNER=python"
)
set PYTHONUTF8=1
"%RF_RUNNER%" -B -m rf_agent %*
set "RF_EXIT=%ERRORLEVEL%"
popd
exit /b %RF_EXIT%
