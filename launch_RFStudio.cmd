@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_studio.ps1" -Mode Browser
if errorlevel 1 pause
