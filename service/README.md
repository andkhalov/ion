---
type: readme
status: draft
links:
  - ../README.md
  - docs/01-data.md
  - docs/02-ontology.md
  - docs/03-benchmarks.md
  - deploy/django/README.md
  - samples/README.md
  - ../research/09-finetune.md
  - ../research/10-finetune-report.md
  - ../standalone/README.md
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
([deploy/django/](deploy/django/README.md)). Страница сайта — шаблон SciLib (`base.html`), внутри — фрагмент
модуля `GET /api/ui`. Напрямую на сервере: `ssh -L 8506:127.0.0.1:8506 scilib-main`, затем http://localhost:8506/
(та же страница без сайта; `/api/*` с файлом `local/ion_token` требует токена — для работы нужен сайт).

## Что принимает

Файлы перетаскиваются на страницу (или выбираются); можно несколько сеансов сразу и zip. Тип
определяется по содержимому, файлы одного сеанса собираются по общему имени.

| Источник | Файлы | Эталон для сравнения |
|---|---|---|
| Digisonde DPS-4/4D | RSF, SBF (+ SAO того же сеанса) | ARTIST из SAO |
| «Парус-А» | `<id>.bin` + паспорт `<id>.csv` (+ `<id>_sc.csv`, `<id>_trace_*.bin`) | автоскейлинг «Паруса» |
| картинки | ИПГ (ipg.geospace.ru), Ion2Png (NOAA), портал GIRO DIDBase, DIAS: PNG/JPEG/GIF | SAO, если приложен |

Картинка ИПГ сопоставляется с разметкой «Паруса» того же сеанса, если `_sc.csv` назван по имени картинки
(`34502-20240404110000.png` + `34502-20240404110000_sc.csv`). Распознаются, но пока не разбираются: MMM и 16C
(Digisonde-256), DFT (дрейф). Декодеры форматов и
картинок — в библиотеке `pyon` (`pyon.parus`, `pyon.pictures`): тот же код, что в обучении E7.
Формат «Парус» и макеты картинок — [docs/01-data.md](docs/01-data.md).

**Образцы** — [samples/](samples/README.md): по 5 сеансов каждого формата (RSF, SBF, «Парус-А», картинки ИПГ,
GIRO, Ion2Png, DIAS) из частей корпуса вне обучения, у каждого — эталон того же сеанса. На странице — блок
«Образцы»: разбор на сервере и скачивание. Сборка из корпуса: `.venv/bin/python -m ionsvc.samples build`.

## Как устроено

```
файлы ──► formats.py ──► каноническая матрица 2×128×128 (O, X; 1–15 МГц × 80–720 км)
            ├ RSF/SBF: pyon.digi_formats.read_canon (тот же путь, что в статье)
            ├ «Парус»: parus.py (формат восстановлен по данным хранилища)
            └ картинки: pyon.pictures (ИПГ, Lowell — Ion2Png и GIRO, DIAS; оси читаются с картинки)
        ──► pipeline.py: U-Net статьи (GPU) → разметка + профиль → pyon.scaler → характеристики
        ──► onto.py: сцена → GraphDB scilib_ion (вывод OWL 2 RL) → формы SHACL → вердикт;
            при нарушении — исправление «снять F1 → E → Es → F1+E», характеристики пересчитываются
        ──► plotdata.py: данные рисунка (эхо — PNG в JSON, контуры областей, следы, профиль, эталон, подписи)
        ──► render.py: сводный рисунок PNG; service.py: запись JSON (local/results/<id>.*)
        ──► app.py: страница и API (FastAPI); static/ionplot.js рисует ионограмму в SVG на странице
```

Локальная версия для своего компьютера (Windows, macOS, Linux; без входа, без GraphDB, с теми же моделями и
интерфейсом) — [../standalone/README.md](../standalone/README.md).

Модели — по источнику входа (`ionsvc/config.py`: `MODELS`, `ROUTE`; `/api/health` показывает обе и маршруты):
сырые данные Digisonde (RSF/SBF) — веса статьи ПРИА (логарифмический штраф, первый прогон, 10 эпох:
`local/runs_archive/round1/E1/lognorm/weights.pt`); «Парус-А» и картинки (ИПГ, Lowell — Ion2Png и GIRO, DIAS) —
дообученная сеть этапа E7 (`local/models/e7_u_lognorm_ep15.pt`, копия `runs/E7/u_lognorm/weights_last.pt`, эпоха 15:
при равных в пределах 0,03 МГц медианах — меньше грубых на проверке, чем у эпохи 11, стоявшей до 2026-12-04 20:50;
постановка — [../research/09-finetune.md](../research/09-finetune.md), отчёт — [../research/10-finetune-report.md](../research/10-finetune-report.md) §7).
Файл весов — вне git (`local/`); без него маршруты E7 переходят на модель статьи.

Качество ([docs/03-benchmarks.md](docs/03-benchmarks.md)): числа статьи воспроизводятся кодом сервиса
поэлементно (0,063 МГц / 75,3 %; 0,060 / 68,7 %; онтология отбраковывает те же 36 из 1989 сцен, ARTIST — 0).
Медиана |ΔfoF2| и доля грубых расхождений по входам до дообучения: RSF — 0,04–0,07 МГц, 2 %; картинки
Ion2Png/GIRO — 0,065–0,105 МГц, 8–9 %; «Парус» и картинки ИПГ — 0,14–0,15 МГц, 23–31 % (провал в 2018–2019 гг.).
После дообучения (E7, эпоха 15; тестовые части по 2000 ионограмм, эталон того же сеанса): DIAS 0,058 МГц и 1,5 %
грубых, «Парус» 2024–2025 0,066 и 3,3 % (окт.–дек. 2018 и 2019 — 0,060 и 2,3 %), ИПГ 0,079 и 6,2 %, картинки GIRO
DB049 0,049 и 1,6 %, Ion2Png 0,045 и 2,0 % — на уровне RSF тех же сеансов; новая станция (Иркутск, картинки GIRO) —
0,234 и 23,6 %, перенос туда не достигнут.

**Рисунок на странице** (`static/ionplot.js`, SVG): эхо (O и X своими цветами, непрозрачность — сила; под
разметкой — серое), области слоёв сети контурами, следы и профиль fp(h), следы и профиль эталона пунктиром,
подписи критических частот (сверху) и высот (справа) с направляющими к следам, имена слоёв у следов, шкалы
с делениями через 0,5 МГц и 10 км, перекрестье с отсчётом частоты, высоты и следов. Переключатели: «с разметкой /
без разметки» (на карточке и для всех сразу), области, следы, подписи, профиль, эталон; выгрузка PNG и SVG того,
что на экране. Цвета слоёв и эха проверены валидатором палитры (дальтонизм, контраст на белом).

API: `POST /api/analyze` (multipart `files`), `GET /api/result/<id>` (JSON с данными рисунка `plot`) и `<id>.png`
(сводный рисунок), `GET /api/recent`, `GET /api/ui` (фрагмент страницы), `GET /api/samples`,
`GET /api/samples/<формат>/<файл>` и `<формат>.zip`, `POST /api/samples/analyze?fmt=&sid=` (разбор образца),
`GET /api/health` (модели и маршруты, устройство, версия онтологии, самопроверка 21/21, склейки `sameAs`).
Если задан `ION_TOKEN` (файл `local/ion_token`), `/api/*` отвечает только с `Authorization: Bearer`.

## Проверки

```bash
.venv/bin/python -m pytest -q tests                 # 15 тестов (один — с GraphDB; рисунок — через node, если есть)
.venv/bin/python -m ionsvc.onto parity              # онтология в GraphDB против pyon.validate: 21/21
.venv/bin/python -m bench.reproduce_paper           # числа статьи кодом сервиса
.venv/bin/python -m bench.collect && .venv/bin/python -m bench.sources   # перенос на другие источники
```

## Каталоги

| Путь | Что |
|---|---|
| `ionsvc/` | модуль: `formats`, `parus`, `picture`, `lowell`, `pipeline`, `onto`, `onto_cases`, `plotdata`, `render`, `service`, `samples`, `app`, `static/` (`app.html` — фрагмент страницы, `shell.html` — страница модуля, `ionplot.js` — рисунок), `data/` (станции, шаблоны цифр) |
| `analysis/` | опись хранилища `ionogram` (`s3io`, `inventory`, `parus_inventory`) |
| `bench/` | воспроизведение статьи, сбор выборок, бенчмарк источников |
| `deploy/django/` | приложение `ion` для сайта (установлено: scilibai.ru `site/ion`) |
| `samples/` | образцы входов: 7 форматов × 5 сеансов с эталоном, README и опись `samples.json` (в git с 2026-12-05; пересборка из корпуса — `python -m ionsvc.samples build`) |
| `docs/` | анализ данных, онтология в GraphDB, бенчмарки |
| `local/` (вне git) | результаты, журналы, выборки, временные файлы |
