@echo off
setlocal
call "%~dp0RF-Agent.cmd" mcp
exit /b %ERRORLEVEL%
