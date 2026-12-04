# -*- coding: utf-8 -*-
"""
finetune_test.py — итоговая оценка E7 (research/09-finetune.md §3, §5): «до» (сеть статьи) и «после»
(дообученная) на одних и тех же ионограммах тестовых частей; онтологический контур на подвыборке сцен.

Наборы: тестовые части источников (pyon.corpus7; до n_test на часть, зерно 0), RSF — проверочная выборка
статьи (4000) и отложенный период JR055-2020 (3699 из 5309, сутки без обучения), «Парус» — по годам и против
ARTIST MO155 на совмещённых сеансах (±7 мин) тестовой части режима 2018–2019.
Меры: медиана |ΔfoF2| (95 % бутстреп по суткам, 2000 повторов, зерно 0), доля в допуске РД, доля грубых,
медиана |Δh′F|, IoU F2, доля без foF2 при наличии эталона; контур — доля отбракованных сцен (pyon.gates,
формы pyshacl; совпадение с GraphDB-путём сервиса — 21/21 и 1989/1989).
Вывод: runs/<этап>/<прогон>/test.json и таблица в TensorBoard (text/test).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pyon import canon, gates, scaler, tblog
from pyon import finetune as F
from pyon import loader as L
from pyon import training as T
from pyon import validate as vd
from pyon.models import UNet

ROOT = F.ROOT
N_BOOT = 2000


def load(weights: Path, dev):
    ck = torch.load(weights, map_location=dev, weights_only=False)
    c = ck["cfg"]
    net = UNet(2, len(canon.CLASSES), base=c["base"], depth=c["depth"], norm=c.get("norm", "batch"),
               dropout=c.get("dropout", 0.0), skip=c.get("skip", True), coords=False, profile=True).to(dev)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net


def boot_ci(d: np.ndarray, clusters: np.ndarray, seed: int = 0):
    ok = np.isfinite(d)
    d, cl = d[ok], clusters[ok]
    if len(d) < 5:
        return [np.nan, np.nan]
    u, inv = np.unique(cl, return_inverse=True)
    groups = [d[inv == k] for k in range(len(u))]
    rng = np.random.default_rng(seed)
    meds = [np.median(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(N_BOOT)]
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def measures(pm, prof, Y, R, meta) -> tuple[dict, np.ndarray]:
    gy = pd.to_numeric(meta.get("gyro", pd.Series(np.nan, index=meta.index)), errors="coerce").fillna(1.3).to_numpy()
    rows = [scaler.scale_vertical(pm[k], T.masked_profile(prof, k), f_b=float(gy[k]), hm_f2=T.hm_of(prof, k)) for k in range(len(pm))]
    f = np.array([r.get("foF2", np.nan) for r in rows]); hF = np.array([r.get("hF", np.nan) for r in rows])
    fr, hr = R[:, L.REF_CHARS.index("foF2")].astype(float), R[:, L.REF_CHARS.index("hF")].astype(float)
    d = np.abs(f - fr); ok = np.isfinite(d)
    days = (meta.station.astype(str) + "|" + pd.to_datetime(meta.time).dt.strftime("%Y-%m-%d")).to_numpy()
    out = {"n": int(len(pm)), "n_pairs": int(ok.sum()), "missing": int((np.isfinite(fr) & ~np.isfinite(f)).sum()),
           "foF2_med": float(np.median(d[ok])) if ok.any() else np.nan, "foF2_ci": boot_ci(d, days),
           "rd_share": float(np.mean(d[ok] <= np.maximum(0.1, 0.02 * fr[ok]))) if ok.any() else np.nan,
           "gross_share": float(np.mean(d[ok] > np.maximum(0.5, 0.05 * fr[ok]))) if ok.any() else np.nan,
           "hF_med": float(np.nanmedian(np.abs(hF - hr))) if np.isfinite(hF - hr).any() else np.nan,
           "IoU_F2": T.segmentation_metrics(pm, Y)["IoU_F2"]}
    return out, f


def gate_share(pm, meta, n: int, procs: int, vocab) -> dict:
    k = min(n, len(pm))
    if not k:
        return {}
    gy = pd.to_numeric(meta.get("gyro", pd.Series(np.nan, index=meta.index)), errors="coerce").fillna(1.3).to_numpy()[:k]
    rate, viol = gates.gate_rate(pm[:k], gates.vertical_scene, vocab, prefix="t", procs=procs, gyros=gy)
    return {"gate_n": k, "gate_rejected": int(sum(viol)), "gate_share": float(rate)}


def colocated(meta: pd.DataFrame, f_parus_label: np.ndarray, f_net: dict, refs: list, tol_s: int = 420) -> dict:
    """«Парус» 34502 против ARTIST соседнего Digisonde MO155 (SAO из пар GIRO и DIAS, ±7 мин): сеть на входе
    «Паруса» и сама разметка «Паруса» — против одного эталона (Крашенинников и Лещенко 2021 — та же площадка, 2018)."""
    from pyon import digi_formats as dfm
    mo = pd.concat([d.loc[d.station == "MO155", ["time", "sao"]] for d in refs]).drop_duplicates("sao")
    if not len(mo):
        return {"n_matched": 0}
    mo["t"] = pd.to_datetime(mo.time)
    mo = mo.sort_values("t")
    ts = mo.t.to_numpy()
    t_p = pd.to_datetime(meta.time).to_numpy()
    j = np.clip(np.searchsorted(ts, t_p), 1, len(ts) - 1)
    best = np.where(np.abs(ts[j] - t_p) < np.abs(ts[j - 1] - t_p), j, j - 1)
    ok = np.abs((ts[best] - t_p).astype("timedelta64[s]").astype(float)) <= tol_s
    art = np.full(len(meta), np.nan)
    for k in np.flatnonzero(ok):
        try:
            art[k] = float(dfm.read_sao(L.E7_RAW / mo.sao.iloc[best[k]])["scaled"].get("foF2", np.nan))
        except Exception:
            pass
    out = {"n_matched": int(np.isfinite(art).sum())}
    for tag, f in [("parus_label", f_parus_label)] + [(f"net_{t}", v) for t, v in f_net.items()]:
        d = np.abs(np.asarray(f, float) - art); good = np.isfinite(d)
        out[tag] = {"n": int(good.sum()), "foF2_med": float(np.median(d[good])) if good.any() else np.nan,
                    "gross": float(np.mean(d[good] > np.maximum(0.5, 0.05 * art[good]))) if good.any() else np.nan}
    return out


def test_sets(mf: dict, n_test: int, seed: int) -> dict:
    sets = {}
    for src, splits in F.TEST_SPLITS.items():
        if src not in mf:
            continue
        for sp in splits:
            te = mf[src][mf[src].split == sp]
            if len(te):
                sets[f"{src}:{sp}"] = (src, F._sample(te, n_test, seed))
    rsf = mf["rsf"]
    paths = set(pd.read_csv(F.RSF_VAL, usecols=["path"]).path)
    sets["rsf:val4000"] = ("rsf", rsf[rsf.path.isin(paths)].reset_index(drop=True))
    mj = pd.read_csv(ROOT / "data/manifest_JR055_2020.csv", low_memory=False).sort_values(["station", "time"]).reset_index(drop=True)
    seen = set(zip(rsf.station, rsf.time))
    days = mj.time.astype(str).str[:10]
    bad = set(days[[(s, t) in seen for s, t in zip(mj.station, mj.time)]])
    sets["rsf:holdout3699"] = ("rsf", mj[~days.isin(bad)].reset_index(drop=True))
    return sets


def run_test(cfg, n_test: int = 2000, gate_n: int = 300, procs: int = 6) -> dict:
    """cfg.limit > 0 — пробный режим (dry): каждый набор усечён до cfg.limit строк."""
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    rundir = ROOT / "runs" / cfg.stage / cfg.run
    nets = {"start": load(ROOT / cfg.init, dev), "e7": load(rundir / "weights.pt", dev)}
    mf = F.manifests()
    sets = test_sets(mf, n_test, cfg.seed)
    if cfg.limit:
        sets = {k: (s_, m_.head(cfg.limit).reset_index(drop=True)) for k, (s_, m_) in sets.items()}
        gate_n = min(gate_n, cfg.limit)
    vocab = vd.load_vocabulary()
    res, t0 = {"run": f"{cfg.stage}/{cfg.run}", "n_test": n_test, "limit": cfg.limit, "sets": {}}, time.time()
    for name, (src, meta) in sets.items():
        data = F.decode(F.dataset(src, meta, False, cfg), cfg.workers)
        if data is None:
            continue
        X, Y, P, R = data
        entry = {}
        for tag, net in nets.items():
            pm, _, prof = T.predict(net, X, dev, profile=True)
            m, f = measures(pm, prof, Y.numpy(), R.numpy(), meta)
            m.update(gate_share(pm, meta, gate_n, procs, vocab))
            m["_f"] = f
            entry[tag] = m
            if src == "parus":
                yr = pd.to_datetime(meta.time).dt.year.to_numpy()
                fr = R.numpy()[:, 0].astype(float)
                d = np.abs(f - fr)
                entry[tag]["by_year"] = {int(y): {"n": int(np.isfinite(d[yr == y]).sum()), "foF2_med": float(np.nanmedian(d[yr == y])),
                                                  "gross": float(np.nanmean(d[yr == y] > np.maximum(0.5, 0.05 * fr[yr == y])))}
                                         for y in np.unique(yr) if np.isfinite(d[yr == y]).any()}
        if name == "parus:test_regime":
            entry["colocated"] = colocated(meta, R.numpy()[:, 0].astype(float), {t: entry[t]["_f"] for t in nets},
                                           [mf[k] for k in ("giro", "dias") if k in mf])
        for t in nets:
            entry[t].pop("_f", None)
        res["sets"][name] = entry
        print(f"  {name:22s} N {entry['e7']['n_pairs']:5d} | до: {entry['start']['foF2_med']:.3f} МГц, грубых {entry['start']['gross_share']:.1%}, "
              f"контур {entry['start'].get('gate_share', np.nan):.1%} | после: {entry['e7']['foF2_med']:.3f} {entry['e7']['foF2_ci']}, "
              f"грубых {entry['e7']['gross_share']:.1%}, контур {entry['e7'].get('gate_share', np.nan):.1%} ({time.time() - t0:.0f} с)", flush=True)
    (rundir / "test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log = tblog.TBLog(rundir / "test_tb")
    lines = ["| набор | N | до: \\|ΔfoF2\\| | до: грубых | после: \\|ΔfoF2\\| [95 %] | после: грубых | в допуске РД | контур до/после |", "|---|---|---|---|---|---|---|---|"]
    for name, e in res["sets"].items():
        a, b = e["start"], e["e7"]
        lines.append(f"| {name} | {b['n_pairs']} | {a['foF2_med']:.3f} | {a['gross_share']:.1%} | {b['foF2_med']:.3f} {b['foF2_ci']} | "
                     f"{b['gross_share']:.1%} | {b['rd_share']:.1%} | {a.get('gate_share', np.nan):.1%} / {b.get('gate_share', np.nan):.1%} |")
    log.text("test/table", "\n".join(lines), 0); log.close()
    print("→", rundir / "test.json")
    return res
