@echo off
setlocal
call "%~dp0RF-Agent.cmd" ui %*
set "RF_UI_EXIT=%ERRORLEVEL%"
if not "%RF_UI_EXIT%"=="0" pause
exit /b %RF_UI_EXIT%
