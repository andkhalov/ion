#!/usr/bin/env bash
# Запуск локальной версии: сервер на 127.0.0.1:8765 (другой порт — ION_PORT=8766 ./start.sh) и страница в браузере.
# Остановка — Ctrl+C. Результаты разборов — var/results, сцены онтологии — var/scenes.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Сначала установите: ./install.sh"; exit 1; }
cd app
exec ../.venv/bin/python -m ionsvc "$@"
