---
type: readme
status: active
links:
  - ../README.md
  - ../../07-experiment-report.md
---
# Скрипты, порождающие рисунки презентации

Запускать из корня проекта: `.venv/bin/python research/presentation/src/<файл>.py`.
Все рисунки пишутся в `research/presentation/fig/`.

| скрипт | что строит |
|---|---|
| `pres_onto.py` | `onto_classes.png` — ядро онтологии; `onto_pipeline.png` — три стадии валидации |
| `pres_cases.py` | `onto_cases.png` — реальные случаи срабатывания форм и ремонта (нужен GPU) |
| `pres_transform.py` | `transform_vz_nz.png` — пересчёт ВЗ→НЗ с формулами на реальном следе |
| `pres_azimuth.py` | `azimuth_ox.png` — веер азимутов и зависимость O/X от направления трассы |
| `pres_map_gan.py` | `map_validation.png` — карта трасс; `gan_arch.png` — архитектура модели шума |
| `pres_relax.py` | `relax_curves.png` — переход дискретного правила в дифференцируемую форму; `relax_layers.png` — три слоя релаксации и правила детача |
| `pres_train.py` | `train_curves.png` — кривые обучения; `artist_compare.png` — сравнение с ARTIST |

Рисунки из основного эксперимента (`figures/`), на которые ссылается документ:
`showcase_chain.png`, `E6_track_sgo-tgo_14d.png`, `E4gan_turing_final.png`.
