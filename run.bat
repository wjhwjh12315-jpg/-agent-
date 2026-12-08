@echo off
REM One-click launcher. Double-click this file, or run:  run.bat [port]
REM It forwards all arguments to run.ps1 (which starts uvicorn).
REM Keep this file ASCII-only: cmd.exe reads .bat in the OEM codepage,
REM and non-ASCII comments break line parsing on some machines.
setlocal
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 pause
endlocal
