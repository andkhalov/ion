#!/usr/bin/env bash
# Установка локальной версии на Linux (x86_64, aarch64) и macOS (Apple Silicon, macOS 14+): окружение .venv в этой
# папке, пакеты — строго по requirements.lock (точные версии и хеши sha256). Нужен Python 3.11 — README.md, «Установка».
# Повторный запуск безопасен: недостающее доставится, установленное проверится. Свой Python: PYTHON=/путь ./install.sh
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64|Linux-aarch64|Darwin-arm64) ;;
  Darwin-x86_64) echo "Mac на процессоре Intel не поддерживается: для torch 2.14 нет сборки под macOS x86_64."; exit 1 ;;
  *) echo "Система $(uname -s) $(uname -m) не поддерживается (README.md, «Системы»)."; exit 1 ;;
esac

is311() { "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' >/dev/null 2>&1; }
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.11 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && is311 "$c"; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ] || ! is311 "$PY"; then
  echo "Не найден Python 3.11 (README.md, «Установка»):"
  echo "  Debian 12: sudo apt install python3.11 python3.11-venv;  Ubuntu: то же (24.04 — PPA deadsnakes);"
  echo "  macOS: установщик 3.11 с https://www.python.org/downloads/macos/ или brew install python@3.11"
  exit 1
fi
echo "Python: $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"

if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv || { echo "Не удалось создать .venv: на Debian/Ubuntu нужен пакет python3.11-venv."; exit 1; }
fi
is311 .venv/bin/python || { echo "В .venv другой Python: удалите папку .venv и запустите ./install.sh снова."; exit 1; }

export PIP_CACHE_DIR="$ROOT/.tools/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1
.venv/bin/python -m pip install --require-hashes --no-deps --only-binary :all: -r requirements.lock
.venv/bin/python tools/check_env.py --smoke
echo "Готово. Запуск: ./start.sh"
