"""python -m ionsvc — запуск локальной версии: сервер на 127.0.0.1 и страница в браузере.

Порт — ION_PORT (по умолчанию 8765). Если порт занят этим же приложением — открывается его страница; если другим
процессом — сообщение и выход. Браузер открывается, когда сервер готов (модели и онтология загружены);
ION_OPEN_BROWSER=0 — не открывать. Остановка — Ctrl+C или закрытие окна.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from ionsvc import config


def _ours(url: str) -> bool:
    try:      # без прокси из окружения: адрес — этот компьютер (urllib не понимает no_proxy вида 127.0.0.0/8)
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "api/health", timeout=3) as r:
            return "routes" in json.loads(r.read())
    except Exception:
        return False


def _busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((config.HOST, port)) == 0


def _open_when_ready(url: str, port: int):
    for _ in range(600):                                  # до 5 минут: первая загрузка моделей и словаря
        if _busy(port):
            webbrowser.open(url)
            return
        time.sleep(0.5)


def main() -> int:
    port, url = config.PORT, f"http://{config.HOST}:{config.PORT}/"
    if _busy(port):
        if _ours(url):
            print(f"Приложение уже запущено: {url}")
            if config.OPEN_BROWSER:
                webbrowser.open(url)
            return 0
        print(f"Порт {port} занят другой программой. Задайте другой: ION_PORT=8766 (см. README.md).")
        return 1
    print(f"Ионограммы — локальная версия: {url}\nЗагрузка моделей и онтологии… Остановить — Ctrl+C или закрыть окно.")
    if config.OPEN_BROWSER:
        threading.Thread(target=_open_when_ready, args=(url, port), daemon=True).start()
    uvicorn.run("ionsvc.app:app", host=config.HOST, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
