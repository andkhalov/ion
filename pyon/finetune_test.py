# -*- coding: utf-8 -*-
"""
finetune_test.py — итоговая оценка E7 (research/09-finetune.md §1, §5): «до» (сеть статьи) и «после»
(дообученная) на одних и тех же ионограммах тестовых частей; онтологический контур на подвыборке сцен.

Наборы: тестовые части источников (pyon.corpus7; до n_test на часть, зерно 0), RSF — проверочная выборка
статьи (4000) и отложенный период JR055-2020 (3699 из 5309, сутки без обучения), «Парус» — по годам и против
ARTIST MO155 на совмещённых сеансах (±7 мин) тестовой части режима 2018–2019.
Меры: медиана |ΔfoF2| (95 % бутстреп по суткам, 2000 повторов, зерно 0), доля в допуске РД, доля грубых,
медиана |Δh′F|, IoU F2, доля без foF2 при наличии эталона; парная разность «после − до» на одних и тех же
ионограммах (медиана |ΔfoF2| и доля грубых, бутстреп по суткам); контур — доля отбракованных сцен (pyon.gates,
формы pyshacl; совпадение с GraphDB-путём сервиса — 21/21 и 1989/1989) и число нарушений по формам.
Вывод: runs/<этап>/<прогон>/test.json, test_values.npz (значения по ионограммам: эталон, обе сети, флаги
контура, сутки) и таблица в TensorBoard (test/table). cfg.limit > 0 — пробный режим: наборы усечены до cfg.limit.
"""
from __future__ import annotations

import json
import re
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


def _gyro(meta: pd.DataFrame) -> np.ndarray:
    g = meta["gyro"] if "gyro" in meta else pd.Series(np.nan, index=meta.index)
    return pd.to_numeric(g, errors="coerce").fillna(1.3).to_numpy()


def _days(meta: pd.DataFrame) -> np.ndarray:
    return (meta.station.astype(str) + "|" + pd.to_datetime(meta.time).dt.strftime("%Y-%m-%d")).to_numpy()


def _gross(d, ref):
    return d > np.maximum(0.5, 0.05 * ref)


_SHAPE = re.compile(r"^\s*([A-ZА-Я]{1,3}\d+[a-z]?)\b")


def _shape_code(msg) -> str:
    """Код формы из сообщения о нарушении («S4: нарушена …» → S4); без кода — текст без IRI сцены."""
    m = _SHAPE.match(str(msg))
    return m.group(1) if m else re.sub(r"http\S+", "", str(msg))[:80].strip()


def _day_index(clusters: np.ndarray) -> list:
    u, inv = np.unique(clusters, return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(len(u))]


def boot_ci(d: np.ndarray, clusters: np.ndarray, seed: int = 0):
    ok = np.isfinite(d)
    d, cl = d[ok], clusters[ok]
    if len(d) < 5:
        return [np.nan, np.nan]
    idx, rng = _day_index(cl), np.random.default_rng(seed)
    meds = [np.median(d[np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])]) for _ in range(N_BOOT)]
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def paired_delta(da: np.ndarray, db: np.ndarray, ref: np.ndarray, clusters: np.ndarray, seed: int = 0) -> dict:
    """Вариант b минус вариант a на одних и тех же ионограммах (где обе сети дали foF2): разность медиан |ΔfoF2|
    и долей грубых; 95 % бутстреп по суткам (сутки — блок, внутри суток ионограммы зависимы)."""
    ok = np.isfinite(da) & np.isfinite(db) & np.isfinite(ref)
    da, db, ref, cl = da[ok], db[ok], ref[ok], clusters[ok]
    if len(da) < 5:
        return {"n": int(len(da)), "d_med": np.nan, "d_med_ci": [np.nan, np.nan], "d_gross": np.nan, "d_gross_ci": [np.nan, np.nan]}
    ga, gb = _gross(da, ref), _gross(db, ref)
    idx, rng = _day_index(cl), np.random.default_rng(seed)
    bm, bg = [], []
    for _ in range(N_BOOT):
        t = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        bm.append(np.median(db[t]) - np.median(da[t])); bg.append(gb[t].mean() - ga[t].mean())
    return {"n": int(len(da)), "n_days": len(idx), "d_med": float(np.median(db) - np.median(da)),
            "d_med_ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            "d_gross": float(gb.mean() - ga.mean()), "d_gross_ci": [float(np.percentile(bg, 2.5)), float(np.percentile(bg, 97.5))]}


def measures(pm, prof, Y, fr, hr, meta, days) -> tuple[dict, np.ndarray, np.ndarray]:
    gy = _gyro(meta)
    rows = [scaler.scale_vertical(pm[k], T.masked_profile(prof, k), f_b=float(gy[k]), hm_f2=T.hm_of(prof, k)) for k in range(len(pm))]
    f = np.array([r.get("foF2", np.nan) for r in rows], float)
    hF = np.array([r.get("hF", np.nan) for r in rows], float)
    d = np.abs(f - fr); ok = np.isfinite(d)
    out = {"n": int(len(pm)), "n_pairs": int(ok.sum()), "missing": int((np.isfinite(fr) & ~np.isfinite(f)).sum()),
           "foF2_med": float(np.median(d[ok])) if ok.any() else np.nan, "foF2_ci": boot_ci(d, days),
           "rd_share": float(np.mean(d[ok] <= np.maximum(0.1, 0.02 * fr[ok]))) if ok.any() else np.nan,
           "gross_share": float(np.mean(_gross(d[ok], fr[ok]))) if ok.any() else np.nan,
           "hF_med": float(np.nanmedian(np.abs(hF - hr))) if np.isfinite(hF - hr).any() else np.nan,
           "IoU_F2": T.segmentation_metrics(pm, Y)["IoU_F2"]}
    return out, f, hF


def by_year(meta: pd.DataFrame, f: np.ndarray, fr: np.ndarray) -> dict:
    yr = pd.to_datetime(meta.time).dt.year.to_numpy()
    d = np.abs(f - fr)
    out = {}
    for y in np.unique(yr):
        s = (yr == y) & np.isfinite(d)
        if s.any():
            out[int(y)] = {"n": int(s.sum()), "foF2_med": float(np.median(d[s])), "gross": float(np.mean(_gross(d[s], fr[s])))}
    return out


def gate_share(pm, meta, n: int, procs: int, vocab) -> tuple[dict, np.ndarray]:
    k = min(n, len(pm))
    if not k:
        return {}, np.zeros(0, np.int8)
    rate, viol, det = gates.gate_rate(pm[:k], gates.vertical_scene, vocab, prefix="t", procs=procs,
                                      gyros=_gyro(meta)[:k], with_details=True)
    shapes = {}
    for d in det:
        for sh in (d or ()):
            code = _shape_code(sh)
            shapes[code] = shapes.get(code, 0) + 1
    return ({"gate_n": k, "gate_rejected": int(sum(viol)), "gate_share": float(rate), "gate_shapes": shapes},
            np.asarray(viol, np.int8))


def colocated(meta: pd.DataFrame, f_parus_label: np.ndarray, f_net: dict, refs: list, tol_s: int = 420) -> dict:
    """«Парус» 34502 против ARTIST соседнего Digisonde MO155 (SAO из пар GIRO и DIAS, ±7 мин): сеть на входе
    «Паруса» и сама разметка «Паруса» — против одного эталона (Крашенинников и Лещенко 2021 — та же площадка, 2018)."""
    from pyon import digi_formats as dfm
    mo = pd.concat([d.loc[d.station == "MO155", ["time", "sao"]] for d in refs]).drop_duplicates("sao")
    if len(mo) < 2:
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
                    "gross": float(np.mean(_gross(d[good], art[good]))) if good.any() else np.nan}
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
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    rundir = ROOT / "runs" / cfg.stage / cfg.run
    nets = {"start": load(ROOT / cfg.init, dev), "e7": load(rundir / "weights.pt", dev)}
    mf = F.manifests()
    sets = test_sets(mf, n_test, cfg.seed)
    if cfg.limit:
        sets = {k: (s_, m_.head(cfg.limit).reset_index(drop=True)) for k, (s_, m_) in sets.items()}
        gate_n = min(gate_n, cfg.limit)
    vocab = vd.load_vocabulary()
    res, vals, t0 = {"run": f"{cfg.stage}/{cfg.run}", "n_test": n_test, "limit": cfg.limit, "sets": {}}, {}, time.time()
    for name, (src, meta) in sets.items():
        data = F.decode(F.dataset(src, meta, False, cfg), cfg.workers)
        if data is None:
            continue
        X, Y, P, R = data
        Rn = R.numpy()
        fr = Rn[:, L.REF_CHARS.index("foF2")].astype(float)
        hr = Rn[:, L.REF_CHARS.index("hF")].astype(float)
        days, key = _days(meta), name.replace(":", "__")
        vals |= {f"{key}__ref_foF2": fr, f"{key}__ref_hF": hr, f"{key}__day": days.astype(str),
                 f"{key}__time": pd.to_datetime(meta.time).dt.strftime("%Y-%m-%dT%H:%M:%S").to_numpy().astype(str)}
        entry, fs = {}, {}
        for tag, net in nets.items():
            pm, _, prof = T.predict(net, X, dev, profile=True)
            m, f, hF = measures(pm, prof, Y.numpy(), fr, hr, meta, days)
            g, viol = gate_share(pm, meta, gate_n, procs, vocab)
            m.update(g)
            if src == "parus":
                m["by_year"] = by_year(meta, f, fr)
            entry[tag], fs[tag] = m, f
            vals |= {f"{key}__{tag}_foF2": f, f"{key}__{tag}_hF": hF, f"{key}__{tag}_gate": viol}
        entry["paired"] = paired_delta(np.abs(fs["start"] - fr), np.abs(fs["e7"] - fr), fr, days)
        if name == "parus:test_regime":
            entry["colocated"] = colocated(meta, fr, fs, [mf[k] for k in ("giro", "dias") if k in mf])
        res["sets"][name] = entry
        a, b, p_ = entry["start"], entry["e7"], entry["paired"]
        print(f"  {name:22s} N {b['n_pairs']:5d} | до: {a['foF2_med']:.3f} МГц, грубых {a['gross_share']:.1%}, контур "
              f"{a.get('gate_share', np.nan):.1%} | после: {b['foF2_med']:.3f}, грубых {b['gross_share']:.1%}, контур "
              f"{b.get('gate_share', np.nan):.1%} | после − до: {p_['d_med']:+.3f} [{p_['d_med_ci'][0]:+.3f}; {p_['d_med_ci'][1]:+.3f}] "
              f"({time.time() - t0:.0f} с)", flush=True)
    rundir.mkdir(parents=True, exist_ok=True)
    (rundir / "test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(rundir / "test_values.npz", **vals)
    log = tblog.TBLog(rundir / "test_tb")
    lines = ["| набор | N | до: \\|ΔfoF2\\| | до: грубых | после: \\|ΔfoF2\\| [95 %] | после: грубых | после − до [95 %] | контур до/после |",
             "|---|---|---|---|---|---|---|---|"]
    for name, e in res["sets"].items():
        a, b, p_ = e["start"], e["e7"], e["paired"]
        lines.append(f"| {name} | {b['n_pairs']} | {a['foF2_med']:.3f} | {a['gross_share']:.1%} | {b['foF2_med']:.3f} "
                     f"[{b['foF2_ci'][0]:.3f}; {b['foF2_ci'][1]:.3f}] | {b['gross_share']:.1%} | {p_['d_med']:+.3f} "
                     f"[{p_['d_med_ci'][0]:+.3f}; {p_['d_med_ci'][1]:+.3f}] | {a.get('gate_share', np.nan):.1%} / {b.get('gate_share', np.nan):.1%} |")
    log.text("test/table", "\n".join(lines), 0); log.close()
    print("→", rundir / "test.json")
    return res


# ---------------------------------------------------------------- суточный ход на фиксированных сутках
SRC_RU = {"giro": "GIRO", "ion2png": "Ion2Png", "dias": "DIAS", "parus": "«Парус»", "ipg": "ИПГ", "rsf": "RSF"}
RUN_RU = {"start": "сеть статьи", "u_lognorm": "E7 со штрафом, эп. 11", "u_lognorm_last": "E7 со штрафом, эп. 15",
          "u_base": "E7 без штрафа, эп. 15"}
# сеть статьи и до двух прогонов: слоты 1–3 эталонной палитры, как в finetune_report (маркер — второй признак)
TRACK_STYLE = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]


def _r3(a) -> list:
    return [round(float(v), 3) if np.isfinite(v) else None for v in np.asarray(a, float)]


def track_stats(f: np.ndarray, ref: np.ndarray) -> dict:
    """Сутки: RMSE и медиана |ΔfoF2|, корреляция Пирсона хода сети с ходом эталона, доля грубых."""
    ok = np.isfinite(f) & np.isfinite(ref)
    if ok.sum() < 3:
        return {"n_ok": int(ok.sum()), "rmse": np.nan, "med_abs": np.nan, "r": np.nan, "gross": np.nan}
    d = f[ok] - ref[ok]
    r = float(np.corrcoef(f[ok], ref[ok])[0, 1]) if np.std(f[ok]) > 0 and np.std(ref[ok]) > 0 else np.nan
    return {"n_ok": int(ok.sum()), "rmse": float(np.sqrt(np.mean(d ** 2))), "med_abs": float(np.median(np.abs(d))),
            "r": r, "gross": float(np.mean(_gross(np.abs(d), ref[ok])))}


def run_tracks(cfg, runs: list[str]) -> dict:
    """Суточный ход foF2 на сутках набора журнала (runs/E7/logging_set.json, выбран до обучения: по источнику спокойные
    и возмущённые сутки тестовой части): эталон, сеть статьи и прогоны E7 (runs/E7/<прогон>/weights.pt). По суткам —
    RMSE, медиана |ΔfoF2|, корреляция с ходом эталона (Э3 §3.5, CLAUDE.md §2.5). В обучении этот ход шёл в TensorBoard
    только рисунком (track/…). Вывод: runs/E7/tracks.json, figures/e7_tracks.png (сеть статьи и первые два прогона)."""
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    nets = {"start": load(ROOT / cfg.init, dev)} | {r: load(ROOT / "runs/E7" / r / "weights.pt", dev) for r in runs}
    mf, lset = F.manifests(), json.loads((ROOT / "runs/E7/logging_set.json").read_text())
    j, out = L.REF_CHARS.index("foF2"), {"runs": list(nets), "days": {}}
    for src, dl_ in lset["days"].items():
        for d in dl_:
            df = mf[src]
            rows = df[(df.station.astype(str) == d["station"]) & (pd.to_datetime(df.time).dt.strftime("%Y-%m-%d") == d["date"])]
            rows = rows.sort_values("time").reset_index(drop=True)
            if cfg.limit:
                rows = rows.head(cfg.limit)
            data = F.decode(F.dataset(src, rows, False, cfg), min(cfg.workers, 4))
            if data is None:
                continue
            ref, t = data[3][:, j].numpy().astype(float), pd.to_datetime(rows.time)
            e = {"src": src, "station": d["station"], "date": d["date"], "disturbed": int(d["disturbed"]), "n": len(rows),
                 "hours": (t.dt.hour + t.dt.minute / 60).round(3).tolist(), "ref": _r3(ref)}
            for name, net in nets.items():
                _, _, f = F.evaluate(net, data, rows, dev)
                e[name] = track_stats(f, ref) | {"foF2": _r3(f)}
            key = f"{src}_{d['date']}_{'возм' if d['disturbed'] else 'спок'}"
            out["days"][key] = e
            print(f"  {key:28s} N {len(rows):3d} | " + " | ".join(
                f"{n}: RMSE {e[n]['rmse']:.3f}, r {e[n]['r']:.3f}" for n in nets), flush=True)
    path = ROOT / "runs/E7/tracks.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("→", path)
    if not cfg.limit:
        print("→", tracks_figure(out, ROOT / "figures/e7_tracks.png"))
    return out


def tracks_figure(out: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = out["runs"][:3]
    keys = list(out["days"])
    srcs = list(dict.fromkeys(out["days"][k]["src"] for k in keys))
    fig, axes = plt.subplots(len(srcs), 2, figsize=(6.9, 1.7 * len(srcs) + 0.6), squeeze=False, sharex=True,
                             constrained_layout=True)
    for i, src in enumerate(srcs):
        for c, q in enumerate((0, 1)):
            ax = axes[i, c]
            e = next((out["days"][k] for k in keys if out["days"][k]["src"] == src and out["days"][k]["disturbed"] == q), None)
            if e is None:
                ax.set_visible(False)
                continue
            h = np.asarray(e["hours"], float)
            ref = np.asarray([np.nan if v is None else v for v in e["ref"]], float)
            for (color, marker), n in zip(TRACK_STYLE, names):
                f = np.asarray([np.nan if v is None else v for v in e[n]["foF2"]], float)
                ok = np.isfinite(f)
                ax.plot(h[ok], f[ok], "-", color=color, lw=1.0, marker=marker, ms=2.2, markevery=4,
                        label=RUN_RU.get(n, f"E7 {n}") if i == 0 and c == 0 else None)
            ok = np.isfinite(ref)
            ax.plot(h[ok], ref[ok], "o", ms=2.0, color="#0b0b0b", label="эталон" if i == 0 and c == 0 else None, zorder=3)
            rm = " / ".join(f"{e[n]['rmse']:.2f}".replace(".", ",") for n in names)
            ax.set_title(f"{SRC_RU.get(src, src)} {e['station']}, {e['date']}, {'возмущённые' if q else 'спокойные'} "
                         f"({e['n']})\nRMSE {rm} МГц", fontsize=6.5, loc="left", color="#0b0b0b", linespacing=1.1)
            ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
            ax.tick_params(labelsize=7, colors="#52514e", length=2)
            ax.grid(color="#e1e0d9", lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if c == 0:
                ax.set_ylabel("foF2, МГц", fontsize=7)
            if i == len(srcs) - 1:
                ax.set_xlabel("UT, ч", fontsize=7)
    fig.legend(loc="outside upper center", ncol=len(names) + 1, frameon=False, fontsize=7,
               title="RMSE в подписях — в порядке легенды", title_fontsize=6.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="#fcfcfb")
    plt.close(fig)
    return path
