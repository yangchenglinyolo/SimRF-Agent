@echo off
setlocal
call "%~dp0RF-Agent.cmd" standalone %*
set "RF_BRIDGE_EXIT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RF_BRIDGE_EXIT%
