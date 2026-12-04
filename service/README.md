---
type: readme
status: draft
links:
  - ../README.md
  - docs/01-data.md
  - docs/02-ontology.md
  - docs/03-benchmarks.md
  - deploy/django/README.md
  - ../research/09-finetune.md
  - ../research/10-finetune-report.md
---

# Сервис ионограмм (прототип)

Модуль лаборатории `laboratory/ion`: на вход — ионограмма вертикального зондирования (файл Digisonde,
«Парус-А» или картинка), на выход — разметка следов слоёв, характеристики ионосферы и рисунок «как у
дигизонда» со сводкой чисел. Каждую разметку проверяет онтология интерпретации ионограмм, её граф
хранится в GraphDB (`scilib_ion`). Модуль изолирован: свой `.venv`, свой порт на 127.0.0.1, свой
репозиторий GraphDB; инфраструктура SciLib (compose, Kafka, Postgres, MinIO) не затрагивается.
Переезд в бэкенд SciLib — после прототипа.

## Запуск

```bash
cd laboratory/ion/service
python3 -m venv .venv && PIP_CACHE_DIR=../local/pip-cache .venv/bin/pip install -r requirements.txt
echo "$PWD/.." > .venv/lib/python3.11/site-packages/ion_root.pth   # pyon и pyonto из лаборатории
.venv/bin/python -m ionsvc.onto load        # словарь и формы → GraphDB scilib_ion (повторно — no-op)
./run.sh start | stop | status              # веб-сервис на 127.0.0.1:8506, журнал local/logs/app.log
```

Опубликовано: **https://scilibai.ru/ion/** — за входом сайта, доступ у сотрудников и группы `ion`
([deploy/django/](deploy/django/README.md)). Напрямую на сервере: `ssh -L 8506:127.0.0.1:8506 scilib-main`,
затем http://localhost:8506/ (страница работает; `/api/*` с файлом `local/ion_token` требует токена).

## Что принимает

Файлы перетаскиваются на страницу (или выбираются); можно несколько сеансов сразу и zip. Тип
определяется по содержимому, файлы одного сеанса собираются по общему имени.

| Источник | Файлы | Эталон для сравнения |
|---|---|---|
| Digisonde DPS-4/4D | RSF, SBF (+ SAO того же сеанса) | ARTIST из SAO |
| «Парус-А» | `<id>.bin` + паспорт `<id>.csv` (+ `<id>_sc.csv`, `<id>_trace_*.bin`) | автоскейлинг «Паруса» |
| картинки | ИПГ (ipg.geospace.ru), Ion2Png (NOAA), портал GIRO DIDBase, DIAS: PNG/JPEG/GIF | SAO, если приложен |

Распознаются, но пока не разбираются: MMM и 16C (Digisonde-256), DFT (дрейф). Декодеры форматов и
картинок — в библиотеке `pyon` (`pyon.parus`, `pyon.pictures`): тот же код, что в обучении E7.
Формат «Парус» и макеты картинок — [docs/01-data.md](docs/01-data.md).

## Как устроено

```
файлы ──► formats.py ──► каноническая матрица 2×128×128 (O, X; 1–15 МГц × 80–720 км)
            ├ RSF/SBF: pyon.digi_formats.read_canon (тот же путь, что в статье)
            ├ «Парус»: parus.py (формат восстановлен по данным хранилища)
            └ картинки: pyon.pictures (ИПГ, Lowell — Ion2Png и GIRO, DIAS; оси читаются с картинки)
        ──► pipeline.py: U-Net статьи (GPU) → разметка + профиль → pyon.scaler → характеристики
        ──► onto.py: сцена → GraphDB scilib_ion (вывод OWL 2 RL) → формы SHACL → вердикт;
            при нарушении — исправление «снять F1 → E → Es → F1+E», характеристики пересчитываются
        ──► render.py: рисунок PNG; service.py: запись JSON (local/results/<id>.*)
        ──► app.py: страница и API (FastAPI)
```

Модели — по источнику входа (`ionsvc/config.py`: `MODELS`, `ROUTE`; `/api/health` показывает обе и маршруты):
сырые данные Digisonde (RSF/SBF) — веса статьи ПРИА (логарифмический штраф, первый прогон, 10 эпох:
`local/runs_archive/round1/E1/lognorm/weights.pt`); «Парус-А» и картинки (ИПГ, Lowell — Ion2Png и GIRO, DIAS) —
дообученная сеть этапа E7 (`local/models/e7_u_lognorm_ep11.pt`, копия `runs/E7/u_lognorm/weights.pt`, эпоха 11;
постановка — [../research/09-finetune.md](../research/09-finetune.md), отчёт — [../research/10-finetune-report.md](../research/10-finetune-report.md)).

Качество ([docs/03-benchmarks.md](docs/03-benchmarks.md)): числа статьи воспроизводятся кодом сервиса
поэлементно (0,063 МГц / 75,3 %; 0,060 / 68,7 %; онтология отбраковывает те же 36 из 1989 сцен, ARTIST — 0).
Медиана |ΔfoF2| и доля грубых расхождений по входам до дообучения: RSF — 0,04–0,07 МГц, 2 %; картинки
Ion2Png/GIRO — 0,065–0,105 МГц, 8–9 %; «Парус» и картинки ИПГ — 0,14–0,15 МГц, 23–31 % (провал в 2018–2019 гг.).
После дообучения (E7, тестовые части по 2000 ионограмм, эталон того же сеанса): DIAS 0,058 МГц и 1,9 % грубых,
«Парус» 2024–2025 0,064 и 5,0 %, ИПГ 0,075 и 10,2 %, картинки GIRO DB049 0,051 и 1,7 %, Ion2Png 0,045 и 2,2 %;
новая станция (Иркутск, картинки GIRO) — 0,233 и 23,7 %, перенос туда не достигнут.

API: `POST /api/analyze` (multipart `files`), `GET /api/result/<id>` и `<id>.png`, `GET /api/recent`,
`GET /api/health` (модель, устройство, версия онтологии, самопроверка 21/21, счётчик склеек `sameAs`).
Если задан `ION_TOKEN` (файл `local/ion_token`), `/api/*` отвечает только с `Authorization: Bearer`.

## Проверки

```bash
.venv/bin/python -m pytest -q tests                 # 6 тестов (один — с GraphDB)
.venv/bin/python -m ionsvc.onto parity              # онтология в GraphDB против pyon.validate: 21/21
.venv/bin/python -m bench.reproduce_paper           # числа статьи кодом сервиса
.venv/bin/python -m bench.collect && .venv/bin/python -m bench.sources   # перенос на другие источники
```

## Каталоги

| Путь | Что |
|---|---|
| `ionsvc/` | модуль: `formats`, `parus`, `picture`, `lowell`, `pipeline`, `onto`, `onto_cases`, `render`, `service`, `app`, `static/index.html`, `data/` (станции, шаблоны цифр) |
| `analysis/` | опись хранилища `ionogram` (`s3io`, `inventory`, `parus_inventory`) |
| `bench/` | воспроизведение статьи, сбор выборок, бенчмарк источников |
| `deploy/django/` | приложение `ion` для сайта (не установлено) |
| `docs/` | анализ данных, онтология в GraphDB, бенчмарки |
| `local/` (вне git) | результаты, журналы, выборки, временные файлы |
