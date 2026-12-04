"""config.py — настройки модуля: пути к весам и онтологии, GraphDB, устройство.

Всё переопределяется переменными окружения ION_* (значения по умолчанию — для scilib-main).
"""
from __future__ import annotations

import os
from pathlib import Path

SERVICE = Path(__file__).resolve().parent.parent          # laboratory/ion/service
ION = SERVICE.parent                                      # laboratory/ion (pyon, pyonto, runs)
LOCAL = Path(os.environ.get("ION_LOCAL", SERVICE / "local"))   # результаты, журналы, временные файлы

# Модель статьи (ПРИА, табл. vz, gate, seeds): вариант «логарифмический штраф», первый прогон (зерно 0,
# 10 эпох, лучшая эпоха по медиане |ΔfoF2|), md5 1f1fe464…; числа статьи считаны с этих весов
# (pria_paper/stats/vz_variants.py → local/runs_archive/round1/E1/lognorm/val_readouts.csv).
WEIGHTS = Path(os.environ.get("ION_WEIGHTS", ION / "local/runs_archive/round1/E1/lognorm/weights.pt"))
MODEL_LABEL = os.environ.get("ION_MODEL_LABEL", "U-Net статьи ПРИА: логарифмический штраф, первый прогон")
DEVICE = os.environ.get("ION_DEVICE", "cuda")

# Модели по источнику входа (этап E7, research/09-finetune.md, итоги — research/10-finetune-report.md): ключ →
# (веса, подпись); маршрут — Sounding.source (RSF, SBF, ПАРУС, КАРТИНКА-ИПГ, КАРТИНКА-LOWELL, КАРТИНКА-DIAS) → ключ.
# Источник без маршрута и пустые таблицы — модель статьи (WEIGHTS).
MODELS: dict[str, tuple[Path, str]] = {}
ROUTE: dict[str, str] = {}

# Онтология: файлы pyonto (источник для загрузки) и репозиторий GraphDB (источник истины в работе).
PYONTO = ION / "pyonto"
GRAPHDB = os.environ.get("ION_GRAPHDB", "http://localhost:7200")
REPO = os.environ.get("ION_REPO", "scilib_ion")
KEEP_SCENES = os.environ.get("ION_KEEP_SCENES", "1") == "1"   # сцены анализов остаются в графе

HOST = os.environ.get("ION_HOST", "127.0.0.1")
PORT = int(os.environ.get("ION_PORT", "8506"))
MAX_UPLOAD = int(os.environ.get("ION_MAX_UPLOAD", str(64 * 2**20)))   # байт на запрос
