---
type: reference
status: done
links:
  - ../../README.md
  - ../../docs/02-ontology.md
---

# Публикация на scilibai.ru/ion/

**Выполнено 2026-12-04** (разрешение владельца): сайт `1f1fea5` + `488cf1e`, группа `ion`, токен —
файлом `service/local/ion_token` (сайт читает его через `ION_API_TOKEN_FILE`; HUP gunicorn вместо
перезапуска службы). Ниже — исходные шаги; отличие от них: токен из файла, а не из окружения службы.

**Обновлено 2026-12-04, вечер** (сайт `80e788b`): `/ion/` — шаблон `ion/templates/ion/page.html` поверх `base.html`
сайта, внутри — фрагмент модуля `GET /api/ui`; прокси передаёт строку запроса и для POST (разбор образцов).
Обновление приложения: скопировать `views.py`, `tests.py`, `templates/` в `site/ion/`, тесты сайта, HUP gunicorn;
модуль перезапускать раньше сайта (страница берёт фрагмент у модуля).

1. Токен модуля: `python3 -c "import secrets; print(secrets.token_urlsafe(32))" > service/local/ion_token`,
   затем `service/run.sh stop && service/run.sh start` — модуль отвечает на `/api/*` только с токеном.
2. Приложение: скопировать `deploy/django/ion/` в `site/ion/`; в `config/settings/base.py`:
   ```python
   INSTALLED_APPS += ["ion"]
   ION_API_URL = os.environ.get("ION_API_URL", "http://localhost:8506")
   ION_API_TOKEN = os.environ.get("ION_API_TOKEN", "")
   ION_API_TIMEOUT = int(os.environ.get("ION_API_TIMEOUT", "120"))
   ION_ACCESS_GROUP = "ion"
   ```
   в `config/urls.py` — в список `urlpatterns` без языкового префикса (рядом с `api/solve/`):
   `path("ion/", include("ion.urls")),`
3. Переменная окружения сайта (файл `EnvironmentFile` службы `scilibai-web`): `ION_API_TOKEN=<тот же токен>`.
4. Доступ: группа `ion` в админке Django (или флаг «сотрудник»); вход — обычный вход сайта.
5. `sudo systemctl restart scilibai-web`; проверка: `/ion/` без входа → перенаправление на вход;
   с входом — страница сервиса; загрузка RSF проходит.
6. Внешний nginx (192.168.88.110): если `client_max_body_size` меньше размера загрузок (zip, пачка
   RSF ≈ 0,2–0,5 МБ на файл), увеличить для scilibai.ru — это делает администратор nginx.

Откат: убрать строку из `urls.py` и `"ion"` из `INSTALLED_APPS`, перезапустить `scilibai-web`;
удалить `service/local/ion_token` и перезапустить модуль.
