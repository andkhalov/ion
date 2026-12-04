"""sources.py — бенчмарк источников: насколько сеть статьи (обучена на RSF DPS-4 с разметкой ARTIST)
переносится на другие входы сервиса. Эталон — разметка того же сеанса: ARTIST (SAO) или автоскейлинг «Паруса».

Наборы — bench/collect.py (local/bench/sets/<набор>/index.csv):
  noaa_png   RSF → сеть и картинка Ion2Png → сеть против ARTIST; согласие картинки с RSF;
  giro_png   картинка портала GIRO → сеть против ARTIST (SAO NOAA того же сеанса) и против RSF;
  parus      «Парус» .bin → сеть против автоскейлинга «Паруса»; проверка восстановления формата —
             доля точек следа «Паруса» F2o на эхе растра; варианты смещения амплитуды 6/12/18 дБ;
  ipg_png    картинка ИПГ → сеть против «Паруса» и против .bin того же сеанса;
  colocated  «Парус» 34502 → сеть против ARTIST соседнего Digisonde MO155 (±7 мин); для сравнения —
             RSF MO155 → сеть против ARTIST и автоскейлинг «Паруса» против ARTIST.
Меры (как в статье): медиана |ΔfoF2| (95 % бутстреп по ионограммам, 2000 повторов, зерно 0), доля
|Δ| ≤ max(0,1 МГц; 2 %) (допуск РД), доля |Δ| > max(0,5 МГц; 5 %) (грубые), медиана |Δh′F|, доля
сцен, отбракованных онтологией (GraphDB), время на ионограмму.

Запуск (из service/): .venv/bin/python -m bench.sources [--procs 6] [--weights W --out J] → local/bench/sources.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ionsvc import config, formats, lowell, parus, picture
from ionsvc.pipeline import Engine, Sounding

SETS = config.LOCAL / "bench/sets"
OUT = config.LOCAL / "bench/sources.json"
rng = np.random.default_rng(0)


def rows(name):
    p = SETS / name / "index.csv"
    if not p.exists():
        return []
    return [r for r in csv.DictReader(open(p)) if r.get("ok", "True") == "True"]


def item(name, fn):
    data = (SETS / name / fn).read_bytes()
    return formats.Item(fn, data, formats.kind_of(fn, data), formats.stem_of(fn))


def metrics(pred, ref, pred_h=None, ref_h=None) -> dict:
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    d = np.abs(pred - ref)
    ok = np.isfinite(d)
    out = {"n_pairs": int(ok.sum()), "n_ref": int(np.isfinite(ref).sum()),
           "pred_missing_where_ref": int((np.isfinite(ref) & ~np.isfinite(pred)).sum())}
    if ok.sum():
        dd, rr = d[ok], ref[ok]
        boots = [np.median(dd[rng.integers(0, len(dd), len(dd))]) for _ in range(2000)]
        out |= {"foF2_med": round(float(np.median(dd)), 3), "foF2_ci": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                "rd_share": round(100 * float((dd <= np.maximum(0.1, 0.02 * rr)).mean()), 1),
                "gross_share": round(100 * float((dd > np.maximum(0.5, 0.05 * rr)).mean()), 1),
                "bias_med": round(float(np.median((pred - ref)[ok])), 3)}
    if pred_h is not None:
        dh = np.abs(np.asarray(pred_h, float) - np.asarray(ref_h, float))
        out |= {"hF_pairs": int(np.isfinite(dh).sum()), "hF_med": round(float(np.nanmedian(dh)), 1) if np.isfinite(dh).any() else None}
    return out


def run(eng, S):
    if not S:
        return [], np.zeros((0, 128, 128), np.int8)
    pm, prof = eng.infer(np.stack([s.x for s in S]))
    return [Engine.characteristics(pm[k], prof[k], S[k].gyro)[0] for k in range(len(S))], pm


_CK = None


def _init():
    global _CK
    from ionsvc.onto import Checker
    _CK = Checker()


def _check(a):
    from pyon import gates
    pm, name, gyro = a
    return bool(_CK.check(gates.vertical_scene(pm, name, gyro), sid=name, keep=False)["violations"])


def onto_rate(pool, pms, gyros, tag) -> dict:
    if not len(pms):
        return {}
    v = pool.map(_check, [(pms[k], f"{tag}{k}", float(gyros[k])) for k in range(len(pms))], chunksize=8)
    return {"rejected": int(sum(v)), "n": len(v), "share": round(100 * sum(v) / len(v), 1)}


def col(chars, key):
    return np.array([c.get(key, np.nan) for c in chars], float)


def noaa_like(eng, pool, name, values=(lowell.ECHO_VALUE,)):
    R = rows(name)
    if not R:
        return None
    raw, pics, refF, refH, fails, resid = [], [], [], [], [], []
    t0 = time.time()
    for r in R:
        fs = r["files"].split("|")
        rawf = next(f for f in fs if f.upper().endswith((".RSF", ".SBF")))
        saof = next(f for f in fs if f.upper().endswith(".SAO"))
        png = next(f for f in fs if f.lower().endswith(".png"))
        s = formats.digisonde(item(name, rawf), item(name, saof), points=False)
        raw.append(s); refF.append(s.reference.get("foF2", np.nan)); refH.append(s.reference.get("hF", np.nan))
        pics.append((png, (SETS / name / png).read_bytes(), s.gyro))
    t_raw = (time.time() - t0) / len(R)
    cr, pmr = run(eng, raw)
    out = {"n": len(R), "rsf": metrics(col(cr, "foF2"), refF, col(cr, "hF"), refH), "read_ms_rsf": round(1e3 * t_raw, 1)}
    out["rsf"]["onto"] = onto_rate(pool, pmr, [s.gyro for s in raw], f"{name}r")
    from PIL import Image
    import io as _io
    # какие картинки макета Lowell (Ion2Png / DIDBase); остальные (DIAS у MO155 и т. п.) — отдельно
    layouts, ims = {}, {}
    for k, (png, data, gyro) in enumerate(pics):
        im = np.asarray(Image.open(_io.BytesIO(data)).convert("RGB"))
        st = R[k]["station"]
        if lowell.is_lowell(im):
            ims[k] = im
            layouts[(st, "Lowell")] = layouts.get((st, "Lowell"), 0) + 1
        else:
            layouts[(st, f"другой макет {im.shape[1]}×{im.shape[0]}")] = layouts.get((st, f"другой макет {im.shape[1]}×{im.shape[0]}"), 0) + 1
    out["png_layouts"] = {f"{a}: {b}": n for (a, b), n in layouts.items()}
    sub = sorted(ims)
    out["rsf_on_lowell_subset"] = metrics(col(cr, "foF2")[sub], np.asarray(refF)[sub], col(cr, "hF")[sub], np.asarray(refH)[sub])
    for v in values:
        S, idx = [], []
        t0 = time.time()
        for k in sub:
            try:
                x, rg = lowell.decode(ims[k], value=v)
                if v == values[0]:
                    resid.append((rg["fit_residual"]["f_MHz"], rg["fit_residual"]["h_km"]))
                S.append(Sounding(x=x, source="PNG", gyro=pics[k][2])); idx.append(k)
            except Exception as e:
                if v == values[0]:
                    fails.append(f"{pics[k][0]}: {type(e).__name__}: {e}"[:160])
        t_png = (time.time() - t0) / max(len(sub), 1)
        cp, pmp = run(eng, S)
        F = np.full(len(R), np.nan); H = np.full(len(R), np.nan)
        F[idx] = col(cp, "foF2"); H[idx] = col(cp, "hF")
        key = f"png_value{v}"
        out[key] = metrics(F[sub], np.asarray(refF)[sub], H[sub], np.asarray(refH)[sub])
        out[key]["vs_rsf"] = metrics(F[sub], col(cr, "foF2")[sub], H[sub], col(cr, "hF")[sub])
        out[key]["decode_ms"] = round(1e3 * t_png, 1)
        out[key]["onto"] = onto_rate(pool, pmp, [pics[k][2] for k in idx], f"{name}p{v}")
    out["png_decode_fail"] = len(fails)
    out["png_decode_fail_examples"] = fails[:5]
    if resid:
        rr = np.array(resid)
        out["axis_fit_residual_p95"] = {"f_MHz": round(float(np.percentile(rr[:, 0], 95)), 3), "h_km": round(float(np.percentile(rr[:, 1], 95)), 2)}
    return out


def parus_groups(name="parus"):
    G = {}
    for r in rows(name):
        G[r["id"]] = (r, r["files"].split("|"))
    return G


def parus_items(gid, fs, name="parus"):
    items = {}
    for f in fs:
        it = item(name, f)
        key = it.kind
        if it.kind == "parus_trace":
            layer = f.rsplit("_trace_", 1)[1][:-4]
            key = f"parus_trace:{layer[:-1]}{'' if layer.endswith('o') else 'x'}"
        items[key] = it
    return items


def trace_hit(s) -> float:
    """Доля точек следа «Паруса» F2o, попадающих на эхо растра O (±1 ячейка) — проверка формата."""
    from pyon import canon
    tr = s.ref_traces.get("F2")
    if tr is None or not len(tr[0]):
        return float("nan")
    f, h = tr
    jf = np.round((f - canon.F_MIN) / (canon.F_MAX - canon.F_MIN) * (canon.NF - 1)).astype(int)
    jh = np.round((h - canon.H_MIN) / (canon.H_MAX - canon.H_MIN) * (canon.NH - 1)).astype(int)
    ok = (jf >= 0) & (jf < canon.NF) & (jh >= 0) & (jh < canon.NH)
    if not ok.any():
        return float("nan")
    o = s.x[0] > 0
    hit = [o[max(0, j - 1):j + 2, max(0, i - 1):i + 2].any() for i, j in zip(jf[ok], jh[ok])]
    return float(np.mean(hit))


def parus_eval(eng, pool, offsets=(6.0, 12.0, 18.0)):
    G = parus_groups()
    if not G:
        return None, {}
    base = {gid: formats.parus_sounding(parus_items(gid, fs)) for gid, (r, fs) in G.items()}
    ids = sorted(base, key=int)
    refF = np.array([base[i].reference.get("foF2", np.nan) for i in ids])
    refH = np.array([base[i].reference.get("hF", np.nan) for i in ids])
    out = {"n": len(ids), "trace_hit_F2o_median": round(float(np.nanmedian([trace_hit(base[i]) for i in ids])), 3)}
    chars_default = None
    for off in offsets:
        S = []
        for i in ids:
            S.append(base[i] if off == parus.OFFSET_DB else _reoffset(base[i], G[i][1], off))
        c, pm = run(eng, S)
        out[f"offset{int(off)}"] = metrics(col(c, "foF2"), refF, col(c, "hF"), refH)
        if off == parus.OFFSET_DB:
            chars_default = dict(zip(ids, c))
            out[f"offset{int(off)}"]["onto"] = onto_rate(pool, pm, [base[i].gyro for i in ids], "pa")
    return out, chars_default


def _reoffset(s, fs, off):
    from dataclasses import replace
    b = next(f for f in fs if f.endswith(".bin") and "_trace_" not in f)
    ion = parus.parse_bin((SETS / "parus" / b).read_bytes())
    pp = next((f for f in fs if f.endswith(".csv") and not f.endswith("_sc.csv")), None)
    if pp:
        ion.meta = parus.parse_passport((SETS / "parus" / pp).read_text(errors="replace"))
    return replace(s, x=parus.to_canon(ion, offset_db=off))


def ipg_eval(eng, pool, parus_chars):
    R = rows("ipg_png")
    if not R:
        return None
    G = parus_groups()
    S, ids, fails = [], [], 0
    for r in R:
        f = r["files"].split("|")[0]
        try:
            s = picture.load(f, (SETS / "ipg_png" / f).read_bytes())
        except Exception:
            fails += 1
            continue
        S.append(s); ids.append(r["id"])
    c, pm = run(eng, S)
    refF = [formats.parus_sounding(parus_items(i, G[i][1])).reference.get("foF2", np.nan) for i in ids]
    refH = [formats.parus_sounding(parus_items(i, G[i][1])).reference.get("hF", np.nan) for i in ids]
    binF = [parus_chars.get(i, {}).get("foF2", np.nan) for i in ids]
    binH = [parus_chars.get(i, {}).get("hF", np.nan) for i in ids]
    return {"n": len(R), "decode_fail": fails, "vs_parus": metrics(col(c, "foF2"), refF, col(c, "hF"), refH),
            "vs_bin": metrics(col(c, "foF2"), binF, col(c, "hF"), binH),
            "onto": onto_rate(pool, pm, [s.gyro for s in S], "ip")}


def colocated_eval(eng, parus_chars):
    R = rows("colocated")
    if not R:
        return None
    G = parus_groups()
    S, pid, dts = [], [], []
    for r in R:
        fs = r["files"].split("|")
        rawf = next(f for f in fs if f.upper().endswith((".RSF", ".SBF")))
        saof = next(f for f in fs if f.upper().endswith(".SAO"))
        S.append(formats.digisonde(item("colocated", rawf), item("colocated", saof), points=False))
        pid.append(r["parus_id"]); dts.append(int(r["dt_s"]))
    c, _ = run(eng, S)
    art = [s.reference.get("foF2", np.nan) for s in S]
    artH = [s.reference.get("hF", np.nan) for s in S]
    pr = [formats.parus_sounding(parus_items(i, G[i][1])).reference for i in pid]
    return {"n": len(R), "dt_abs_median_s": float(np.median(np.abs(dts))),
            "net_on_parus_vs_artist": metrics([parus_chars.get(i, {}).get("foF2", np.nan) for i in pid], art,
                                              [parus_chars.get(i, {}).get("hF", np.nan) for i in pid], artH),
            "net_on_rsf_vs_artist": metrics(col(c, "foF2"), art, col(c, "hF"), artH),
            "parus_scaling_vs_artist": metrics([p.get("foF2", np.nan) for p in pr], art, [p.get("hF", np.nan) for p in pr], artH)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--only", default="", help="через запятую: noaa_png,giro_png,parus (parus включает ipg_png и colocated)")
    ap.add_argument("--weights", default=str(config.WEIGHTS), help="веса сети (по умолчанию — сервиса; E7 — runs/E7/<прогон>/weights.pt)")
    ap.add_argument("--out", default=str(OUT), help="сводка (по умолчанию local/bench/sources.json)")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else {"noaa_png", "giro_png", "parus"}
    out = Path(a.out)
    eng = Engine(weights=a.weights, ontology=False)
    res = json.loads(out.read_text()) if out.exists() else {}
    res["weights"] = str(a.weights)

    def dump(key):
        print(key, json.dumps(res[key], ensure_ascii=False), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                  default=lambda v: None if isinstance(v, float) and math.isnan(v) else str(v)))

    with get_context("spawn").Pool(a.procs, initializer=_init) as pool:
        for name in ("noaa_png", "giro_png"):
            if name in only:
                res[name] = noaa_like(eng, pool, name, values=tuple(dict.fromkeys((lowell.ECHO_VALUE, 120, 80, 50))))
                dump(name)
        if "parus" in only:
            res["parus"], pc = parus_eval(eng, pool, offsets=(parus.OFFSET_DB,))   # рабочее смещение (калибровка 2026-12-03)
            dump("parus")
            res["ipg_png"] = ipg_eval(eng, pool, pc or {})
            dump("ipg_png")
            res["colocated"] = colocated_eval(eng, pc or {})
            dump("colocated")
    print("→", out)


if __name__ == "__main__":
    main()
