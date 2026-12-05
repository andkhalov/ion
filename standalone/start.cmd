@echo off
rem Start the local version on Windows (see README.md). Runs tools\start.ps1; stop with Ctrl+C or close the window.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start.ps1" %*
if errorlevel 1 pause
