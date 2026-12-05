"""app.py — локальное веб-приложение: страница с перетаскиванием файлов и API (как у сервиса scilibai.ru/ion).

  GET  /                  страница (static/shell.html + фрагмент static/app.html + ionplot.js)
  GET  /api/ui            фрагмент страницы
  POST /api/analyze       multipart files[] → {results: [...], skipped: [...]}
  GET  /api/result/<id>   запись результата (JSON, с данными рисунка plot); /api/result/<id>.png — сводный рисунок
  GET  /api/scene/<id>.ttl сцена онтологии и отчёт проверки (Turtle)
  GET  /api/recent        последние результаты
  GET  /api/health        модели, устройство, онтология (версия, самопроверка N/N, склейки sameAs)

Отличия от сервиса (service/ionsvc/app.py): нет блока образцов и его API (образцы — папка samples/), нет токена
и входа — сервер слушает только 127.0.0.1; онтология проверяется в процессе (ionsvc.onto), сцены — var/scenes/.

Запуск: start.cmd / ./start.sh (или из app/: python -m ionsvc).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from ionsvc import config
from ionsvc.onto import SCENES
from ionsvc.service import RESULTS, Service

# Сценарии гигиены самопроверки намеренно содержат литералы с ошибкой типа (H0): rdflib пишет на каждый трассировку,
# в окне приложения она выглядела бы как сбой. Вердикты от этого не зависят — гигиена их ловит (самопроверка 21/21).
logging.getLogger("rdflib.term").setLevel(logging.ERROR)
STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Ионограммы — локальная версия", docs_url=None, redoc_url=None)
app.mount("/fonts", StaticFiles(directory=STATIC / "fonts"), name="fonts")      # шрифты страницы — без Google Fonts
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


@app.get("/api/scene/{rid}.ttl")
def scene(rid: str):
    p = SCENES / f"{_rid(rid)}.ttl"
    if not p.exists():
        raise HTTPException(404, "сцена не сохранялась (гигиена не пройдена или ION_KEEP_SCENES=0)")
    return FileResponse(p, media_type="text/turtle; charset=utf-8", filename=f"scene-{rid}.ttl")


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
            "ontology": {"engine": config.ONTOLOGY_ENGINE,
                         "version": eng.checker.version if eng and eng.checker else None,
                         "selftest": state["selftest"]}}
