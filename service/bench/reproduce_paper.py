"""reproduce_paper.py — числа статьи ПРИА, пересчитанные кодом сервиса (путь загрузки файлов → сеть →
измеритель → онтология в GraphDB). Веса — те же, что в статье (config.WEIGHTS: первый прогон lognorm).

1) Проверочная выборка, 4000 ионограмм (local/runs_archive/round1/E1/lognorm/val_readouts.csv):
   поэлементное совпадение считываний сервиса с сохранёнными считываниями статьи; медиана |ΔfoF2|,
   доля foF2 в допуске РД (|Δ| ≤ max(0,1 МГц; 2 %)), медиана |Δh′F| против ARTIST.
2) Отложенный период JR055-2020: 3699 из 5309 ионограмм (сутки без ионограмм в обучении).
3) Контур онтологии, 1989 сцен E2 (возмущённые 989 + спокойные 1000): сцены из разметки сети →
   ionsvc.onto.Checker (GraphDB + pyshacl) → число отбракованных и поэлементное совпадение; сцены из
   разметки ARTIST → должно быть 0. Гирочастота сцен — как в статье (manifest gyro, иначе 1,3 МГц).
Статья (табл. vz, gate; вариант «логарифмический штраф», первый прогон): 0,063 / 75,3 % / 6,2 км;
0,060 / 68,7 % / 6,6 км; 36 из 1989 (возмущённые 17, спокойные 19), ARTIST 0.

Запуск (из service/): .venv/bin/python -m bench.reproduce_paper [--procs 6] [--skip-gate]
Вывод: local/bench/reproduce_paper.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ionsvc import config, formats
from ionsvc.pipeline import Engine

ION = config.ION
R1 = ION / "local/runs_archive/round1"
OUT = config.LOCAL / "bench/reproduce_paper.json"
# пробные прогоны пишут в reproduce_paper_limit<N>.json
PAPER = {"val": {"n": 4000, "foF2_med": 0.063, "rd_share": 75.3, "hF_med": 6.2},
         "holdout": {"n": 3699, "foF2_med": 0.060, "rd_share": 68.7, "hF_med": 6.6},
         "gate": {"n": 1989, "rejected": 36, "disturbed": 17, "quiet": 19, "artist": 0}}
COMPARE = ["foF2", "foF1", "foE", "foEs", "fmin", "hF", "hF2", "hE", "hmF2", "fxI", "MUF3000"]


BROKEN = []


def sounding(path: str, sao: str | None):
    """Как pyon.loader.VerticalDataset: при ошибке чтения сырья ИЛИ SAO — пустая матрица (так считала статья)."""
    from pyon import canon
    from pyon import digi_formats as dfm
    from ionsvc.pipeline import Sounding
    try:
        s = _sounding(path, sao)
        sd = dfm.read_sao(str(ION / sao))
        canon.masks_from_sao(sd); canon.profile_from_sao(sd)
        return s
    except Exception as e:
        BROKEN.append((path, f"{type(e).__name__}: {e}"))
        return Sounding(x=np.zeros((2, canon.NH, canon.NF), np.uint8), source="BROKEN", name=path)


def _sounding(path: str, sao: str | None):
    rsf = ION / path
    it = formats.Item(rsf.name, rsf.read_bytes(), "", "")
    it.kind = formats.kind_of(it.name, it.data)
    si = None
    if isinstance(sao, str) and (ION / sao).exists():
        sp = ION / sao
        si = formats.Item(sp.name, sp.read_bytes(), "sao", "")
    return formats.digisonde(it, si, points=False)


def run_set(eng: Engine, paths, saos):
    t0 = time.time()
    S = [sounding(p, s) for p, s in zip(paths, saos)]
    t1 = time.time()
    pm, prof = eng.infer(np.stack([s.x for s in S]))
    t2 = time.time()
    rows = [Engine.characteristics(pm[k], prof[k], S[k].gyro)[0] for k in range(len(S))]
    nb = sum(1 for s in S if s.source == "BROKEN")
    return S, pm, pd.DataFrame(rows), {"broken_as_zero": nb, "read_s": round(t1 - t0, 1), "infer_s": round(t2 - t1, 2),
                                       "per_ionogram_ms": round(1e3 * (time.time() - t0) / len(S), 2)}


def same(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-6)


def stats(pred, art_f, pred_h, art_h) -> dict:
    d = np.abs(np.asarray(pred, float) - np.asarray(art_f, float))
    ok = np.isfinite(d)
    tol = np.maximum(0.1, 0.02 * np.asarray(art_f, float))
    dh = np.abs(np.asarray(pred_h, float) - np.asarray(art_h, float))
    return {"n_foF2": int(ok.sum()), "foF2_med": round(float(np.median(d[ok])), 4),
            "rd_share": round(100 * float((d[ok] <= tol[ok]).mean()), 1),
            "n_hF": int(np.isfinite(dh).sum()), "hF_med": round(float(np.nanmedian(dh)), 2)}


def agreement(df_service: pd.DataFrame, readouts: pd.DataFrame) -> dict:
    """% поэлементно равных значений (|Δ| < 1e-6 или оба NaN) и наибольшее |Δ| сервиса и статьи."""
    out = {}
    for c in COMPARE:
        if f"{c}_pred" not in readouts:
            continue
        a, b = df_service[c].values.astype(float), readouts[f"{c}_pred"].values.astype(float)
        d = np.abs(a - b)
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        out[c] = {"equal_pct": round(100 * float(same(a, b).mean()), 2),
                  "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else 0.0, "nan_mismatch": nan_mismatch}
    return out


# ----------------------------------------------------------------------------- контур онтологии
_CK = None


def _init():
    global _CK
    from ionsvc.onto import Checker
    _CK = Checker()


def _check(args):
    from pyon import gates
    pm, name, gyro = args
    r = _CK.check(gates.vertical_scene(pm, name, gyro), sid=name, keep=False)
    return bool(r["violations"]), tuple(sorted({m.split(":")[0] for m in r["violations"]})), r["hygiene_ok"]


def gate(eng: Engine, procs: int, limit: int = 0) -> dict:
    from pyon import canon
    from pyon import digi_formats as dfm
    smp = pd.read_csv(R1 / "E2/lognorm/samples.csv", low_memory=False)
    smp = smp.head(limit) if limit else smp
    man = pd.concat([pd.read_csv(ION / m, low_memory=False, usecols=["path", "sao", "station", "time"])
                     for m in ("data/manifest.csv", "data/manifest_e1.csv")]).drop_duplicates(["station", "time"])
    m = smp.merge(man, on=["station", "time"], how="left")
    assert m.path.notna().all(), f"нет пути для {int(m.path.isna().sum())} сцен"
    S, pm, _, tm = run_set(eng, m.path.values, m.sao.values)
    gy = np.where(np.isfinite(m.gyro.astype(float)), m.gyro.astype(float), 1.3)
    jobs = [(pm[k], f"g{k}", float(gy[k])) for k in range(len(m))]
    art = []
    for k, s in enumerate(m.sao.values):
        sao = dfm.read_sao(ION / s)
        art.append((canon.masks_from_sao(sao), f"a{k}", float(gy[k])))
    t0 = time.time()
    with get_context("spawn").Pool(procs, initializer=_init) as pool:
        res = pool.map(_check, jobs, chunksize=8)
        res_a = pool.map(_check, art, chunksize=8)
    viol = np.array([v for v, _, _ in res])
    paper = m.viol.astype(str).str.lower().eq("true").values
    grp = m.group.values
    return {"n": len(m), "rejected": int(viol.sum()),
            "disturbed": int(viol[grp == "disturbed"].sum()), "quiet": int(viol[grp == "quiet"].sum()),
            "artist": int(sum(v for v, _, _ in res_a)),
            "agreement_with_paper_flags": round(100 * float((viol == paper).mean()), 2),
            "disagree_idx": [int(i) for i in np.flatnonzero(viol != paper)][:20],
            "hygiene_fail": int(sum(not h for _, _, h in res)),
            "shapes": pd.Series([";".join(c) for _, c, _ in res if c]).value_counts().to_dict(),
            "seconds": round(time.time() - t0, 1), "read_infer": tm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="dry/smoke: первые N элементов каждого набора")
    a = ap.parse_args()
    eng = Engine(ontology=False)
    out = {"weights": str(config.WEIGHTS), "epoch": eng.epoch, "paper": PAPER}

    ro = pd.read_csv(R1 / "E1/lognorm/val_readouts.csv", low_memory=False)
    ro = ro.head(a.limit) if a.limit else ro
    man = pd.read_csv(ION / "data/manifest.csv", low_memory=False, usecols=["path", "sao"])
    saos = ro[["path"]].merge(man, on="path", how="left").sao.values
    _, _, df, tm = run_set(eng, ro.path.values, saos)
    out["val"] = {**stats(df.foF2, ro.foF2_artist, df.hF, ro.hF_artist), "agreement_pct": agreement(df, ro),
                  "paper_readouts": stats(ro.foF2_pred, ro.foF2_artist, ro.hF_pred, ro.hF_artist), "timing": tm}
    print("val", json.dumps(out["val"], ensure_ascii=False), flush=True)

    ext = pd.read_csv(R1 / "E1ext/lognorm/val_readouts.csv", low_memory=False)
    mj = pd.read_csv(ION / "data/manifest_JR055_2020.csv", low_memory=False).sort_values(["station", "time"]).reset_index(drop=True)
    assert len(mj) == len(ext)
    tr = pd.read_csv(ION / "data/manifest_e1.csv", low_memory=False, usecols=["station", "time"])
    seen = set(zip(tr.station, tr.time))
    days = mj.time.astype(str).str[:10]
    day_in_train = set(days[[(s, t) in seen for s, t in zip(mj.station, mj.time)]])
    indep = ~days.isin(day_in_train).values
    if a.limit:
        mj, ext, indep = mj.head(a.limit), ext.head(a.limit), indep[:a.limit]
    _, _, df2, tm2 = run_set(eng, mj.path.values, mj.sao.values)
    e, d2 = ext[indep].reset_index(drop=True), df2[indep].reset_index(drop=True)
    out["holdout"] = {**stats(d2.foF2, e.foF2_artist, d2.hF, e.hF_artist), "n_all": len(ext), "n_independent": int(indep.sum()),
                      "agreement_pct": agreement(df2, ext), "paper_readouts": stats(e.foF2_pred, e.foF2_artist, e.hF_pred, e.hF_artist),
                      "timing": tm2}
    print("holdout", json.dumps(out["holdout"], ensure_ascii=False), flush=True)
    if not a.skip_gate:
        out["gate"] = gate(eng, a.procs, a.limit)
        print("gate", json.dumps(out["gate"], ensure_ascii=False), flush=True)
    dst = OUT.with_name(f"reproduce_paper_limit{a.limit}.json") if a.limit else OUT
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else str(v)))
    print("→", dst)


if __name__ == "__main__":
    main()
