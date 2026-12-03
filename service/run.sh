#!/usr/bin/env bash
# Запуск/остановка/состояние веб-сервиса модуля (127.0.0.1:8506). Журнал — local/logs/app.log.
set -euo pipefail
cd "$(dirname "$0")"
PIDF=local/app.pid; mkdir -p local/logs
# токен для прокси сайта (deploy/django/README.md): если файл есть — /api/* только с ним
[[ -f local/ion_token ]] && export ION_TOKEN="$(cat local/ion_token)"
case "${1:-start}" in
  start)
    if [[ -f $PIDF ]] && kill -0 "$(cat $PIDF)" 2>/dev/null; then echo "уже запущен, PID $(cat $PIDF)"; exit 0; fi
    setsid nohup .venv/bin/uvicorn ionsvc.app:app --host "${ION_HOST:-127.0.0.1}" --port "${ION_PORT:-8506}" \
      >> local/logs/app.log 2>&1 < /dev/null & echo $! > $PIDF; echo "запущен, PID $(cat $PIDF)";;
  stop)
    if [[ -f $PIDF ]] && kill "$(cat $PIDF)" 2>/dev/null; then
      for _ in $(seq 1 30); do kill -0 "$(cat $PIDF)" 2>/dev/null || break; sleep 1; done
      rm -f $PIDF; echo остановлен
    else echo "не запущен"; fi;;
  status)
    curl -s -m 5 "http://${ION_HOST:-127.0.0.1}:${ION_PORT:-8506}/api/health" || echo "не отвечает";;
esac
