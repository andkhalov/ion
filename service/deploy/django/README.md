---
type: reference
status: draft
links:
  - ../../README.md
  - ../../docs/02-ontology.md
---

# Публикация на scilibai.ru/ion/ (подготовлено, не включено)

Сайт не изменён. Шаги ниже выполняются только после согласия владельца: они меняют репозиторий
сайта (`andkhalov/scilibai_site`) и перезапускают `scilibai-web`.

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
