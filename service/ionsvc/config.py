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
# E7/u_lognorm, эпоха 15 (последняя; md5 fa4e419a…; копия runs/E7/u_lognorm/weights_last.pt). Выбрана правилом для
# сервиса (DIARY 2026-12-04 19:58, до теста): медианы, различающиеся меньше 0,03 МГц, равны — наименьшая доля грубых на
# проверке; эпоха 11 (критерий Э6) давала больше грубых на «Парусе» и ИПГ (отчёт 10 §4.1, §7). На тестовых частях
# медиана |ΔfoF2|: DIAS 0,292 → 0,058 МГц, «Парус» 2024–2025 0,144 → 0,066, ИПГ 0,171 → 0,079, GIRO DB049 0,091 → 0,049,
# Ion2Png 0,075 → 0,045; на RSF — больше отбраковок контура (отложенный период 5 → 14 из 300), поэтому RSF/SBF
# остаются у модели статьи. Откат на эпоху 11: ION_E7_WEIGHTS=…/local/models/e7_u_lognorm_ep11.pt.
E7_WEIGHTS = Path(os.environ.get("ION_E7_WEIGHTS", LOCAL / "models/e7_u_lognorm_ep15.pt"))
MODELS: dict[str, tuple[Path, str]] = (
    {"e7": (E7_WEIGHTS, "U-Net E7: дообучение на картинках и «Парусе-А» (логарифмический штраф, эпоха 15)")}
    if E7_WEIGHTS.exists() else {})
ROUTE: dict[str, str] = {"ПАРУС": "e7", "КАРТИНКА-ИПГ": "e7", "КАРТИНКА-LOWELL": "e7", "КАРТИНКА-DIAS": "e7"}

# Измеренная точность (модель, источник) → примечание к результату: медиана |ΔfoF2| и доля грубых расхождений
# |Δ| > max(0,5 МГц; 5 %) против эталона. Модель статьи — тестовые части E7 до дообучения (runs/E7/u_lognorm/test.json,
# «start»); E7 — те же части после (runs/E7/u_lognorm_last/test.json, эпоха 15; research/10-finetune-report.md §4.1, §7).
QUALITY: dict[tuple[str, str], str] = {
    ("paper", "RSF"): "точность сети статьи на RSF: медиана |ΔfoF2| 0,060 МГц, грубых 4,0 % против ARTIST "
                      "(отложенный период JR055-2020, 3672 ионограммы)",
    ("paper", "SBF"): "на SBF точность отдельно не измерялась; на RSF — медиана |ΔfoF2| 0,060 МГц, грубых 4,0 % против ARTIST",
    ("paper", "ПАРУС"): "сеть статьи на «Парусе»: медиана |ΔfoF2| 0,144 МГц, грубых 21 % (2024–2025); в 2018–2019 гг. — провалы",
    ("paper", "КАРТИНКА-ИПГ"): "сеть статьи на картинке ИПГ: медиана |ΔfoF2| 0,171 МГц, грубых 25 % против «Паруса» (2024–2025)",
    ("paper", "КАРТИНКА-LOWELL"): "сеть статьи на картинке Lowell: медиана |ΔfoF2| 0,075–0,091 МГц, грубых 6–7 % против ARTIST",
    ("paper", "КАРТИНКА-DIAS"): "сеть статьи на картинке DIAS: медиана |ΔfoF2| 0,292 МГц, грубых 30 % против ARTIST",
    ("e7", "ПАРУС"): "точность E7 на «Парусе»: медиана |ΔfoF2| 0,066 МГц, грубых 3,3 % против автоскейлинга «Паруса» "
                     "(тест 2024–2025, 2000 сеансов; окт.–дек. 2018 и 2019 — 0,060 МГц, 2,3 %)",
    ("e7", "КАРТИНКА-ИПГ"): "точность E7 на картинке ИПГ: медиана |ΔfoF2| 0,079 МГц, грубых 6,2 % против «Паруса» "
                            "(тест 2024–2025, 2000 сеансов)",
    ("e7", "КАРТИНКА-LOWELL"): "точность E7 на картинке Lowell: медиана |ΔfoF2| 0,049 МГц (GIRO DB049 2016) и 0,045 МГц "
                               "(Ion2Png 2015–2016), грубых 1,6 и 2,0 %; на станции вне обучения (IR352) — 0,234 МГц, грубых 24 %",
    ("e7", "КАРТИНКА-DIAS"): "точность E7 на картинке DIAS: медиана |ΔfoF2| 0,058 МГц, грубых 1,5 % против ARTIST (MO155 2018–2019)",
}

# Онтология: файлы pyonto (источник для загрузки) и репозиторий GraphDB (источник истины в работе).
PYONTO = ION / "pyonto"
GRAPHDB = os.environ.get("ION_GRAPHDB", "http://localhost:7200")
REPO = os.environ.get("ION_REPO", "scilib_ion")
KEEP_SCENES = os.environ.get("ION_KEEP_SCENES", "1") == "1"   # сцены анализов остаются в графе

HOST = os.environ.get("ION_HOST", "127.0.0.1")
PORT = int(os.environ.get("ION_PORT", "8506"))
MAX_UPLOAD = int(os.environ.get("ION_MAX_UPLOAD", str(64 * 2**20)))   # байт на запрос
