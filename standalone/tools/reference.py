"""reference.py — разбор всех образцов (samples/) кодом приложения и краткая запись итогов для сравнения.

  python tools/reference.py OUT.json            — разобрать 35 образцов в процессе (как POST /api/analyze) → OUT.json
  python tools/reference.py --compare A.json B.json [--service DIR] — сравнить две записи (и, если задано, с
                                                    сохранёнными результатами сервиса DIR/<id>.json той же модели)

Запуск из standalone/ окружением .venv (CPU) или любым другим с теми же пакетами; устройство — ION_DEVICE, папка
результатов — ION_LOCAL (чтобы не смешивать с var/). Ожидаемые значения тестов (tests/expected_samples.json) получены
этим скриптом на сервере, где работает сервис: тот же код на GPU (CUDA), см. docs/04-reproducibility.md.
Сравнение: дискретное (слои, нарушения онтологии, исправление, источник, модель) — точно; характеристики — с допуском
1e-6 (числа, снятые с решётки) и 0,05 км / 0,005 МГц для величин головы профиля (hm*, MUF*, M3000F2, NmF2).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEIGHTS = ("hm", "ym", "B0", "B1")            # непрерывные высоты (голова профиля) — допуск 0,05 км
FREQS = ("MUF", "M3000", "Nm", "fxI")           # непрерывные частоты и производные от них — допуск 0,005 МГц


def run() -> dict:
    sys.path.insert(0, str(ROOT / "app"))
    from ionsvc.service import Service
    cat = json.loads((ROOT / "samples/samples.json").read_text(encoding="utf-8"))
    svc = Service()
    out = {"device": str(svc.engine.dev), "torch": __import__("torch").__version__, "samples": {}}
    for f in cat["formats"]:
        for s in f["sessions"]:
            files = [(x["name"], (ROOT / "samples" / f["id"] / x["name"]).read_bytes()) for x in s["files"]]
            r = svc.analyze(files)
            assert len(r["results"]) == 1 and not r["skipped"], (f["id"], s["id"], r["skipped"])
            rec = r["results"][0]
            o = rec["ontology"] or {}
            out["samples"][f"{f['id']}/{s['id']}"] = {
                "id": rec["id"], "source": rec["source"], "model_key": rec["model_key"], "layers": rec["layers_found"],
                "hygiene_ok": o.get("hygiene_ok"), "violations": sorted({m.split(":")[0] for m in o.get("violations", [])}),
                "warnings": sorted({m.split(":")[0] for m in o.get("warnings", [])}),
                "repair": (o.get("repair") or {}).get("applied"),
                "chars": {k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v)
                          for k, v in sorted((rec["characteristics"] or {}).items())}}
            print(f"  {f['id']:16s} {s['id']:24s} {rec['model_key']:5s} foF2 {rec['characteristics'].get('foF2')}", flush=True)
    return out


def _tol(key: str) -> float:
    if key.startswith(HEIGHTS):
        return 0.05
    if key.startswith(FREQS):
        return 0.005
    return 1e-6                                       # снятое с решётки (частоты 0,11 МГц, высоты 5 км) — точно


def diff(a: dict, b: dict) -> list[str]:
    """Расхождения записи b относительно a (по одному образцу)."""
    out = []
    for k in ("id", "source", "model_key", "layers", "hygiene_ok", "violations", "warnings", "repair"):
        if a.get(k) != b.get(k):
            out.append(f"{k}: {a.get(k)} ≠ {b.get(k)}")
    ca, cb = a.get("chars") or {}, b.get("chars") or {}
    for k in sorted(set(ca) | set(cb)):
        x, y = ca.get(k), cb.get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if abs(x - y) > _tol(k):
                out.append(f"{k}: {x} ≠ {y}")
        elif x != y:
            out.append(f"{k}: {x} ≠ {y}")
    return out


def compact_service(rec: dict) -> dict:
    o = rec.get("ontology") or {}
    return {"id": rec["id"], "source": rec["source"], "model_key": rec.get("model_key"), "layers": rec["layers_found"],
            "hygiene_ok": o.get("hygiene_ok"), "violations": sorted({m.split(":")[0] for m in o.get("violations", [])}),
            "warnings": sorted({m.split(":")[0] for m in o.get("warnings", [])}), "repair": (o.get("repair") or {}).get("applied"),
            "chars": {k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v)
                      for k, v in sorted((rec.get("characteristics") or {}).items())}}


def compare(pa: str, pb: str, service_dir: str | None = None) -> int:
    A, B = json.loads(Path(pa).read_text()), json.loads(Path(pb).read_text())
    bad = 0
    print(f"{pa} ({A['device']}, torch {A['torch']})  vs  {pb} ({B['device']}, torch {B['torch']})")
    for key in A["samples"]:
        d = diff(A["samples"][key], B["samples"].get(key, {}))
        bad += bool(d)
        if d:
            print(f"  ≠ {key}: " + "; ".join(d[:6]))
    print(f"  образцов {len(A['samples'])}, с расхождениями {bad}")
    if service_dir:
        n = same = 0
        for key, a in A["samples"].items():
            p = Path(service_dir) / f"{a['id']}.json"
            if not p.exists():
                continue
            rec = json.loads(p.read_text())
            want = "эпоха 15" if a["model_key"] == "e7" else "статьи"
            if want not in (rec.get("model") or ""):
                continue                                        # сервис разбирал этот образец другой моделью
            n += 1
            d = diff(a, compact_service(rec))
            same += not d
            if d:
                print(f"  ≠ сервис {key}: " + "; ".join(d[:6]))
        print(f"  с сервисом (GraphDB, GPU; та же модель): совпало {same} из {n}")
        bad += n - same
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        svc_dir = sys.argv[sys.argv.index("--service") + 1] if "--service" in sys.argv else None
        sys.exit(compare(sys.argv[2], sys.argv[3], svc_dir))
    res = run()
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", sys.argv[1], f"({len(res['samples'])} образцов, {res['device']})")
