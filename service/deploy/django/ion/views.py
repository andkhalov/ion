"""ion/views.py — сервис ионограмм на scilibai.ru/ion/ за входом сайта.

Страница — шаблон сайта (ion/page.html поверх base.html: шапка, подвал, палитра и шрифты SciLib), внутри —
фрагмент модуля laboratory/ion/service (GET /api/ui: разметка, стили под .ion-app, рисунок ionplot.js).
/ion/api/* — прокси к модулю (127.0.0.1:8506, тот же хост, что solver-api) с заголовком
Authorization: Bearer ION_API_TOKEN (без токена модуль на /api/* не отвечает); строка запроса передаётся
и для POST (разбор образца: /api/samples/analyze?fmt=…&sid=…).

Доступ: вошедший пользователь — сотрудник (is_staff) или участник группы ION_ACCESS_GROUP («ion»).
"""
from __future__ import annotations

import requests
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.http import HttpResponse
from django.shortcuts import render
from django.utils.safestring import mark_safe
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
        r = requests.get(settings.ION_API_URL.rstrip("/") + "/api/ui", headers=_headers(), timeout=10)
        r.raise_for_status()
        ui = mark_safe(r.text)                 # фрагмент собственного модуля с localhost, не пользовательский ввод
    except requests.RequestException:
        ui = None
    return render(request, "ion/page.html", {"ui": ui}, status=200 if ui else 503)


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
            r = requests.post(url, params=request.GET, files=files or None, headers=_headers(),
                              timeout=settings.ION_API_TIMEOUT)
        else:
            r = requests.get(url, params=request.GET, headers=_headers(), timeout=settings.ION_API_TIMEOUT)
    except requests.RequestException:
        return _unavailable()
    resp = HttpResponse(r.content, status=r.status_code,
                        content_type=r.headers.get("Content-Type", "application/octet-stream"))
    if "Content-Disposition" in r.headers:
        resp["Content-Disposition"] = r.headers["Content-Disposition"]
    return resp
