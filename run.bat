@echo off
REM 双击启动（内部转调 run.ps1）
setlocal
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 pause
endlocal
