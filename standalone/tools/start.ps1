# Запуск локальной версии на Windows: сервер на 127.0.0.1:8765 (другой порт — переменная ION_PORT) и страница в
# браузере. Остановка — Ctrl+C или закрыть окно. Запускается из start.cmd.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VPy)) { Write-Host "Сначала установите: install.cmd"; exit 1 }
Set-Location (Join-Path $Root "app")
& $VPy -m ionsvc @args
exit $LASTEXITCODE
