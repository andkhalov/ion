"""ion/views.py — сервис ионограмм на scilibai.ru/ion/ за входом сайта: прокси к модулю
laboratory/ion/service (127.0.0.1:8506, тот же хост, что solver-api).

Доступ: вошедший пользователь — сотрудник (is_staff) или участник группы ION_ACCESS_GROUP («ion»).
К модулю — с заголовком Authorization: Bearer ION_API_TOKEN (без токена модуль на /api/* не отвечает).
Страница модуля использует относительные ссылки, поэтому работает под префиксом /ion/ без правок.
"""
from __future__ import annotations

import requests
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.http import HttpResponse
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_http_methods


def _allowed(user) -> bool:
    return user.is_staff or user.groups.filter(name=getattr(settings, "ION_ACCESS_GROUP", "ion")).exists()


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.ION_API_TOKEN}"} if settings.ION_API_TOKEN else {}


def _unavailable():
    return HttpResponse('{"detail": "сервис ионограмм недоступен"}', status=503, content_type="application/json")


@login_required
@ensure_csrf_cookie
def page(request):
    if not _allowed(request.user):
        raise PermissionDenied
    try:
        r = requests.get(settings.ION_API_URL.rstrip("/") + "/", timeout=10)
    except requests.RequestException:
        return _unavailable()
    return HttpResponse(r.content, status=r.status_code, content_type="text/html; charset=utf-8")


@login_required
@require_http_methods(["GET", "POST"])
def api(request, rest: str):
    if not _allowed(request.user):
        raise PermissionDenied
    url = f"{settings.ION_API_URL.rstrip('/')}/api/{rest}"
    try:
        if request.method == "POST":
            files = [("files", (f.name, f, f.content_type or "application/octet-stream"))
                     for f in request.FILES.getlist("files")]
            r = requests.post(url, files=files, headers=_headers(), timeout=settings.ION_API_TIMEOUT)
        else:
            r = requests.get(url, params=request.GET, headers=_headers(), timeout=settings.ION_API_TIMEOUT)
    except requests.RequestException:
        return _unavailable()
    resp = HttpResponse(r.content, status=r.status_code,
                        content_type=r.headers.get("Content-Type", "application/octet-stream"))
    if "Content-Disposition" in r.headers:
        resp["Content-Disposition"] = r.headers["Content-Disposition"]
    return resp
