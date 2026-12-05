# Установка локальной версии на Windows (x64): окружение .venv в этой папке, пакеты — строго по requirements.lock
# (точные версии и хеши sha256). Нужен Python 3.11 с python.org — README.md, «Установка». Запускается из install.cmd.
# Повторный запуск безопасен. Свой Python: переменная окружения PYTHON = полный путь к python.exe 3.11.
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONUTF8 = "1"          # вывод Python по-русски и при перенаправлении (в файл, в CI): кодировка UTF-8
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64") { Write-Host "Нужен 64-битный Windows на процессоре x64 (README.md, «Системы»)."; exit 1 }

function Test-Py311([string]$Exe, [string[]]$Extra) {
    try { & $Exe @Extra -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" *> $null; return ($LASTEXITCODE -eq 0) }
    catch { return $false }
}

$Py = $null; $PyArgs = @()
if ($env:PYTHON -and (Test-Py311 $env:PYTHON @())) { $Py = $env:PYTHON }
elseif ((Get-Command py -ErrorAction SilentlyContinue) -and (Test-Py311 "py" @("-3.11"))) { $Py = "py"; $PyArgs = @("-3.11") }
elseif ((Get-Command python -ErrorAction SilentlyContinue) -and (Test-Py311 "python" @())) { $Py = "python" }
if (-not $Py) {
    Write-Host "Не найден Python 3.11. Установите его: https://www.python.org/downloads/windows/ — Python 3.11,"
    Write-Host "Windows installer (64-bit); затем запустите install.cmd снова (README.md, «Установка»)."
    exit 1
}
& $Py @PyArgs -c "import sys; print('Python:', sys.executable, sys.version.split()[0])"

$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VPy)) {
    & $Py @PyArgs -m venv (Join-Path $Root ".venv")
    if ($LASTEXITCODE -ne 0) { Write-Host "Не удалось создать окружение .venv."; exit 1 }
}
if (-not (Test-Py311 $VPy @())) { Write-Host "В .venv другой Python: удалите папку .venv и запустите install.cmd снова."; exit 1 }

$env:PIP_CACHE_DIR = Join-Path $Root ".tools\pip-cache"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PYTHONNOUSERSITE = "1"
& $VPy -m pip install --require-hashes --no-deps --only-binary ":all:" -r (Join-Path $Root "requirements.lock")
if ($LASTEXITCODE -ne 0) { Write-Host "Установка пакетов не удалась — см. сообщение выше и README.md, «Если не получилось»."; exit 1 }
& $VPy (Join-Path $Root "tools\check_env.py") --smoke
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "Готово. Запуск: start.cmd"
exit 0
