"""service.py — общий слой для веб-приложения и командной строки: файлы → сеансы → конвейер →
данные рисунка для страницы (plotdata), сводный рисунок (PNG) и запись (JSON) в local/results/<id>.*.

Запуск из командной строки (из service/):  python -m ionsvc.service файл [файл …]
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ionsvc import config, formats, plotdata, render
from ionsvc.pipeline import Engine, Sounding

RESULTS = config.LOCAL / "results"


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def record(rid: str, s: Sounding, res: dict, ms: dict, plot: dict | None = None) -> dict:
    onto = res.get("onto") or {}
    chars = res["chars_final"]
    return _clean({
        "id": rid, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": s.files, "source": s.source, "station": s.station, "station_name": s.station_name,
        "time": s.time, "lat": s.lat, "lon": s.lon, "gyro_MHz": s.gyro, "gyro_source": s.gyro_src,
        "reference": s.reference_name, "notes": s.notes, "model": res.get("model_name"), "model_key": res.get("model_key"),
        "table": render.table_rows(chars, s.reference),
        "muf": {str(d): chars.get(f"MUF{d}") for d in render.scaler.MUF_DISTANCES},
        "characteristics": {k: v for k, v in chars.items()},
        "characteristics_before_repair": {k: v for k, v in res["chars"].items()} if res.get("repair") else None,
        "ontology": {"version": onto.get("version"), "hygiene_ok": onto.get("hygiene_ok"),
                     "violations": sorted(set(onto.get("violations", []))), "warnings": sorted(set(onto.get("warnings", []))),
                     "scene_graph": onto.get("scene_iri"), "repair": res.get("repair"), "ms": onto.get("ms")} if onto else None,
        "layers_found": [c for c in ("F2", "F1", "E", "Es") if (res["pm_final"] == ["BG", "F2", "F1", "E", "Es"].index(c)).sum()],
        "timing_ms": ms, "png": f"{rid}.png", "plot": plot,
    })


class Service:
    def __init__(self):
        self.engine = Engine()                                  # модель статьи — по умолчанию
        self.engines, self.labels = {"paper": self.engine}, {"paper": config.MODEL_LABEL}
        for key, (weights, label) in config.MODELS.items():    # модели E7 по источнику входа (config.ROUTE)
            self.engines[key], self.labels[key] = Engine(weights, checker=self.engine.checker), label
        RESULTS.mkdir(parents=True, exist_ok=True)

    def engine_for(self, source: str) -> tuple[str, Engine]:
        key = config.ROUTE.get(source, "paper")
        return (key, self.engines[key]) if key in self.engines else ("paper", self.engine)

    def analyze(self, files: list[tuple[str, bytes]]) -> dict:
        t0 = time.perf_counter()
        sounds, skipped = formats.soundings(files)
        t1 = time.perf_counter()
        out = []
        for s in sounds:
            rid = hashlib.sha256(s.x.tobytes() + "|".join(sorted(s.files)).encode()).hexdigest()[:16]
            ta = time.perf_counter()
            key, eng = self.engine_for(s.source)
            res = eng.run(s, rid)
            res["model_name"], res["model_key"] = self.labels[key], key
            if config.QUALITY.get((key, s.source)):
                s.notes.append(config.QUALITY[(key, s.source)])
            tb = time.perf_counter()
            plot = plotdata.build(s, res)
            tp = time.perf_counter()
            render.figure(s, res, RESULTS / f"{rid}.png")
            tc = time.perf_counter()
            ms = {"read": round(1e3 * (t1 - t0) / max(len(sounds), 1), 1), **{k: round(v, 1) for k, v in res["ms"].items()},
                  "plot": round(1e3 * (tp - tb), 1), "render": round(1e3 * (tc - tp), 1),
                  "total": round(1e3 * (tc - ta) + 1e3 * (t1 - t0) / max(len(sounds), 1), 1)}
            rec = record(rid, s, res, ms, plot)
            (RESULTS / f"{rid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
            out.append(rec)
        return {"results": out, "skipped": skipped}


if __name__ == "__main__":
    svc = Service()
    files = [(Path(p).name, Path(p).read_bytes()) for p in sys.argv[1:]]
    r = svc.analyze(files)
    for rec in r["results"]:
        o = rec["ontology"] or {}
        print(f"== {rec['id']} {rec['source']} {rec['station']} {rec['time']} | f_B {rec['gyro_MHz']} ({rec['gyro_source']})")
        print("   " + "  ".join(f"{t['label']}={t['model']}" + (f"[{t['ref']}]" if t['ref'] != '—' else "") for t in rec["table"][:8]))
        print(f"   онтология: гигиена {o.get('hygiene_ok')} нарушения {[m.split(':')[0] for m in o.get('violations', [])]} "
              f"ремонт {(o.get('repair') or {}).get('applied')} | {rec['timing_ms']} | слои {rec['layers_found']}")
        for n in rec["notes"]:
            print("   note:", n)
    for s in r["skipped"]:
        print("SKIP", s)
