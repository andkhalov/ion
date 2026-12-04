"""app.py — веб-сервис модуля: страница с перетаскиванием файлов и API.

  GET  /                  страница модуля без сайта (static/shell.html + фрагмент)
  GET  /api/ui            фрагмент страницы (static/app.html + ionplot.js) — его встраивает шаблон сайта
  POST /api/analyze       multipart files[] → {results: [...], skipped: [...]}
  GET  /api/result/<id>   запись результата (JSON, с данными рисунка plot); /api/result/<id>.png — сводный рисунок
  GET  /api/recent        последние результаты
  GET  /api/samples       опись образцов (service/samples/samples.json)
  GET  /api/samples/<формат>/<файл>, /api/samples/<формат>.zip — файлы образцов
  POST /api/samples/analyze?fmt=<формат>&sid=<сеанс> — разбор образца на сервере (без загрузки файлов)
  GET  /api/health        модель, устройство, онтология (версия, самопроверка N/N, склейки sameAs)

Доступ: слушает 127.0.0.1 (config.HOST); если задан ION_TOKEN — /api/* только с заголовком
Authorization: Bearer <токен> (его добавляет прокси сайта, как для solver-api). Ссылки на странице
относительные — модуль работает и в корне, и под префиксом /ion/ у прокси.

Запуск (из service/): .venv/bin/uvicorn ionsvc.app:app --host 127.0.0.1 --port 8506
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from ionsvc import config, samples
from ionsvc.service import RESULTS, Service

STATIC = Path(__file__).parent / "static"
TOKEN = os.environ.get("ION_TOKEN", "")
app = FastAPI(title="SciLib — ионограммы", docs_url=None, redoc_url=None)
state = {"service": None, "selftest": None, "started": time.time(), "lock": threading.Lock()}


def svc() -> Service:
    if state["service"] is None:
        with state["lock"]:
            if state["service"] is None:
                state["service"] = Service()
    return state["service"]


def _selftest():
    from ionsvc.onto import codes
    from ionsvc.onto_cases import regression_cases
    t0, ok, fails = time.time(), 0, []
    ck = svc().engine.checker
    cases = regression_cases()
    for title, scene, expect_v, expect_h, expect_w in cases:
        r = ck.check(scene, keep=False)
        good = r["hygiene_ok"] == expect_h and codes(r["violations"]) == sorted(expect_v) and \
            all(w in codes(r["warnings"]) for w in (expect_w or []))
        ok += good
        if not good:
            fails.append(title)
    state["selftest"] = {"passed": ok, "total": len(cases), "failed": fails, "seconds": round(time.time() - t0, 1),
                         "sameas_leaks": ck.sameas_leaks()}


@app.on_event("startup")
def _startup():
    svc()
    threading.Thread(target=_selftest, daemon=True).start()


@app.middleware("http")
async def _auth(request: Request, call_next):
    if TOKEN and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        if request.headers.get("authorization", "") != f"Bearer {TOKEN}":
            return JSONResponse({"detail": "нужен токен доступа"}, status_code=401)
    return await call_next(request)


def _ui() -> str:
    html = (STATIC / "app.html").read_text(encoding="utf-8")
    return html.replace("/*IONPLOT*/", (STATIC / "ionplot.js").read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "shell.html").read_text(encoding="utf-8").replace("<!--APP-->", _ui())


@app.get("/api/ui", response_class=HTMLResponse)
def ui():
    return _ui()


@app.post("/api/analyze")
async def analyze(files: list[UploadFile] = File(...)):
    got, total = [], 0
    for f in files[:50]:
        data = await f.read()
        total += len(data)
        if total > config.MAX_UPLOAD:
            raise HTTPException(413, f"больше {config.MAX_UPLOAD // 2**20} МБ за запрос")
        got.append((Path(f.filename or "file").name, data))
    if not got:
        raise HTTPException(400, "нет файлов")
    return svc().analyze(got)


def _rid(rid: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{16}", rid):
        raise HTTPException(404, "нет такого результата")
    return rid


@app.get("/api/result/{rid}.png")
def result_png(rid: str):
    p = RESULTS / f"{_rid(rid)}.png"
    if not p.exists():
        raise HTTPException(404, "нет рисунка")
    return FileResponse(p, media_type="image/png", filename=f"ionogram-{rid}.png")


@app.get("/api/result/{rid}")
def result(rid: str):
    p = RESULTS / f"{_rid(rid)}.json"
    if not p.exists():
        raise HTTPException(404, "нет такого результата")
    return json.loads(p.read_text())


@app.get("/api/recent")
def recent(n: int = 12):
    files = sorted(RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:max(1, min(n, 50))]
    out = []
    for p in files:
        r = json.loads(p.read_text())
        out.append({k: r.get(k) for k in ("id", "created", "source", "station", "station_name", "time", "model_key")} |
                   {"foF2": (r.get("characteristics") or {}).get("foF2"),
                    "violations": len((r.get("ontology") or {}).get("violations") or [])})
    return out


@app.get("/api/samples")
def samples_catalog():
    return samples.catalog()


def _sample_fmt(fmt: str) -> dict:
    for f in samples.catalog()["formats"]:
        if f["id"] == fmt:
            return f
    raise HTTPException(404, "нет такого формата образцов")


@app.get("/api/samples/{fmt}.zip")
def samples_zip(fmt: str):
    f = _sample_fmt(fmt)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(samples.DIR / "README.md", "README.md")
        for s in f["sessions"]:
            for x in s["files"]:
                z.write(samples.DIR / fmt / x["name"], f"{fmt}/{x['name']}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fmt}.zip"'})


@app.get("/api/samples/{fmt}/{name}")
def sample_file(fmt: str, name: str):
    f = _sample_fmt(fmt)
    if not any(x["name"] == name for s in f["sessions"] for x in s["files"]):
        raise HTTPException(404, "нет такого файла")
    return FileResponse(samples.DIR / fmt / name, media_type="application/octet-stream", filename=name)


@app.post("/api/samples/analyze")
def sample_analyze(fmt: str, sid: str):
    try:
        paths = samples.session_files(fmt, sid)
    except KeyError:
        raise HTTPException(404, "нет такого образца")
    return svc().analyze([(p.name, p.read_bytes()) for p in paths])


@app.get("/api/health")
def health():
    s = state["service"]
    eng = s.engine if s else None
    return {"ok": s is not None, "uptime_s": round(time.time() - state["started"]),
            "model": config.MODEL_LABEL if eng else None, "weights": eng.weights if eng else None,
            "epoch": eng.epoch if eng else None,
            "device": str(eng.dev) if eng else None,
            "models": {k: {"label": s.labels[k], "weights": e.weights, "epoch": e.epoch} for k, e in s.engines.items()} if s else None,
            "routes": config.ROUTE,
            "ontology": {"repository": f"{config.GRAPHDB}/repositories/{config.REPO}",
                         "version": eng.checker.version if eng and eng.checker else None,
                         "selftest": state["selftest"]}}
