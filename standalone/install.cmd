@echo off
rem Install the local version on Windows x64 (see README.md). Runs tools\install.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install.ps1"
set RC=%ERRORLEVEL%
pause
exit /b %RC%
