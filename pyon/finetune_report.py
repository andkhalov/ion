# -*- coding: utf-8 -*-
"""
finetune_report.py — сводка E7 по гипотезам H1–H6 (research/09-finetune.md §1 и операционализация там же,
записанная до результатов). Читает runs/E7/<прогон>/{test.json, test_values.npz, bench_sources.json, metrics.csv}
и runs/E7/start/bench_sources.json (сеть статьи на тех же наборах бенчмарка сервиса); печатает таблицы markdown,
пишет runs/E7/report.json. Решение по гипотезе — «да», «нет» или «нет данных».

Запуск: python -m pyon.finetune_report [--main u_lognorm] [--control u_base] [--out …json] [--fig …png | --fig '']
Дополнительное сравнение при равном числе эпох (research/10-finetune-report.md §4, H6): --main u_lognorm_last
(последняя эпоха прогона u_lognorm) --out runs/E7/report_last.json --fig ''.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pyon.finetune_test import paired_delta

ROOT = Path(__file__).resolve().parent.parent
E7 = ROOT / "runs/E7"
MARGIN = 0.005                                  # МГц: порог «не хуже» (H5, H6)


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if not n:
        return [math.nan, math.nan]
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def mcnemar_exact(b: int, c: int) -> float:
    """Точный двусторонний критерий Мак-Нимара: b — отбраковано только первым вариантом, c — только вторым."""
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(run: str, base: Path = E7) -> dict:
    d = base / run
    out = {"test": None, "values": None, "bench": None, "best": None}
    if (d / "test.json").exists():
        out["test"] = json.loads((d / "test.json").read_text())["sets"]
    if (d / "test_values.npz").exists():
        out["values"] = dict(np.load(d / "test_values.npz"))
    if (d / "bench_sources.json").exists():
        out["bench"] = json.loads((d / "bench_sources.json").read_text())
    if (d / "metrics.csv").exists():
        m = pd.read_csv(d / "metrics.csv")
        out["best"] = m.loc[m["val/mean/foF2_med"].idxmin()].to_dict()
    return out


def verdict(ok) -> str:
    return "нет данных" if ok is None else ("да" if ok else "нет")


def hypotheses(main: dict, control: dict, start_bench: dict | None) -> dict:
    T, B, res = main["test"] or {}, main["bench"], {}
    # H1 — картинки Lowell против RSF того же сеанса (бенчмарк сервиса, одна и та же сеть)
    if B and all(k in B for k in ("noaa_png", "giro_png")):
        rows = {}
        for k in ("noaa_png", "giro_png"):
            pic, rsf = B[k]["png_value50"], B[k]["rsf_on_lowell_subset"]
            before = (start_bench or {}).get(k, {}).get("png_value50", {})
            rows[k] = {"pic_med": pic["foF2_med"], "pic_ci": pic["foF2_ci"], "pic_gross_pct": pic["gross_share"], "n": pic["n_pairs"],
                       "rsf_med": rsf["foF2_med"], "ratio": pic["foF2_med"] / rsf["foF2_med"],
                       "pic_med_before": before.get("foF2_med"), "pic_gross_pct_before": before.get("gross_share"),
                       "ok": pic["foF2_med"] <= 1.2 * rsf["foF2_med"] and pic["gross_share"] <= 4.0}
        res["H1"] = {"sets": rows, "ok": all(r["ok"] for r in rows.values())}
    else:
        res["H1"] = {"ok": None}
    # H2 — новая станция IR352 против медианы станций обучения (проверочная часть GIRO в выбранную эпоху)
    e = T.get("giro:test_station", {}).get("e7")
    ref = (main["best"] or {}).get("val/giro/foF2_med")
    res["H2"] = {"ok": None} if e is None or ref is None else {
        "test_med": e["foF2_med"], "test_ci": e["foF2_ci"], "train_stations_med": ref, "ratio": e["foF2_med"] / ref,
        "n": e["n_pairs"], "ok": e["foF2_med"] <= 1.3 * ref}
    # H3 — DIAS MO155 2018–2019
    e = T.get("dias:test", {}).get("e7")
    res["H3"] = {"ok": None} if e is None else {"med": e["foF2_med"], "ci": e["foF2_ci"], "gross": e["gross_share"], "n": e["n_pairs"],
                                                 "ok": e["foF2_med"] <= 0.08 and e["gross_share"] <= 0.05}
    # H4 — «Парус» 2024–2025 и режим окт.–дек. 2018/2019
    e, r = T.get("parus:test", {}).get("e7"), T.get("parus:test_regime", {}).get("e7")
    res["H4"] = {"ok": None} if e is None or r is None else {
        "med": e["foF2_med"], "ci": e["foF2_ci"], "gross": e["gross_share"], "n": e["n_pairs"],
        "regime_gross": r["gross_share"], "regime_n": r["n_pairs"],
        "ok": e["foF2_med"] <= 0.10 and e["gross_share"] <= 0.08 and r["gross_share"] <= 0.15}
    # H5 — без забывания RSF
    rows = {}
    for k in ("rsf:val4000", "rsf:holdout3699"):
        if k in T:
            a, b = T[k]["start"], T[k]["e7"]
            rows[k] = {"d_med": b["foF2_med"] - a["foF2_med"], "paired": T[k]["paired"], "d_rd_pp": 100 * (b["rd_share"] - a["rd_share"]),
                       "ok": b["foF2_med"] - a["foF2_med"] <= MARGIN and b["rd_share"] - a["rd_share"] >= -0.02}
    res["H5"] = {"sets": rows, "ok": all(r["ok"] for r in rows.values()) if len(rows) == 2 else None}
    # H6 — с штрафом против без штрафа: парно на одних и тех же ионограммах и сценах
    vm, vc = main["values"], control["values"]
    if vm is None or vc is None:
        res["H6"] = {"ok": None}
    else:
        keys = sorted({k.rsplit("__", 1)[0] for k in vm if k.endswith("__ref_foF2")} & {k.rsplit("__", 1)[0] for k in vc if k.endswith("__ref_foF2")})
        per, A, Bv, R, D, gm, gc = {}, [], [], [], [], [], []
        for k in keys:
            ref, day = vm[f"{k}__ref_foF2"], vm[f"{k}__day"]
            da, db = np.abs(vc[f"{k}__e7_foF2"] - ref), np.abs(vm[f"{k}__e7_foF2"] - ref)
            per[k.replace("__", ":")] = paired_delta(da, db, ref, day)
            A.append(da); Bv.append(db); R.append(ref); D.append(day)
            gm.append(vm[f"{k}__e7_gate"]); gc.append(vc[f"{k}__e7_gate"])
        pooled = paired_delta(np.concatenate(A), np.concatenate(Bv), np.concatenate(R), np.concatenate(D))
        gm, gc = np.concatenate(gm).astype(bool), np.concatenate(gc).astype(bool)
        n = len(gm)
        gate = {"n": n, "main": int(gm.sum()), "control": int(gc.sum()), "main_ci": wilson(int(gm.sum()), n),
                "control_ci": wilson(int(gc.sum()), n), "only_main": int((gm & ~gc).sum()), "only_control": int((gc & ~gm).sum())}
        gate["p_mcnemar"] = mcnemar_exact(gate["only_main"], gate["only_control"])
        res["H6"] = {"per_set": per, "pooled": pooled, "gate": gate,
                     "accuracy_ok": pooled["d_med"] <= MARGIN, "fewer_rejections": gate["main"] < gate["control"],
                     "ok": pooled["d_med"] <= MARGIN and gate["main"] < gate["control"]}
    return res


SET_RU = {"giro:test": "GIRO DB049 2016", "giro:test_station": "GIRO IR352 (новая станция)",
          "ion2png:test": "Ion2Png DB049 2015–2016", "dias:test": "DIAS MO155 2018–2019",
          "parus:test": "«Парус» 2024–2025", "parus:test_regime": "«Парус» окт.–дек. 2018, 2019",
          "ipg:test": "ИПГ 2024–2025", "ipg:test_regime": "ИПГ окт.–дек. 2018, 2019",
          "rsf:val4000": "RSF, проверочная статьи", "rsf:holdout3699": "RSF, отложенный период"}
# категориальные слоты 1–3 эталонной палитры (проверены валидатором dataviz на всех парах); форма маркера —
# второй признак (печать в оттенках серого, контраст бирюзового < 3:1 — к рисунку прилагается таблица §3)
SERIES = [("start", "сеть статьи", "#2a78d6", "o"), ("main", "E7 со штрафом", "#eb6834", "s"),
          ("control", "E7 без штрафа", "#1baf7a", "^")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def figure(main: dict, control: dict, out: Path) -> Path:
    """Медиана |ΔfoF2| (95 % бутстреп по суткам) и доля грубых по тестовым наборам: сеть статьи и варианты E7."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    T, C = main["test"], (control or {}).get("test") or {}
    names = [n for n in SET_RU if n in T] + [n for n in T if n not in SET_RU]
    y = np.arange(len(names))[::-1].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 0.34 * len(names) + 1.4), sharey=True, gridspec_kw={"width_ratios": [3, 2], "wspace": 0.06})
    ep = {"main": (main.get("best") or {}).get("epoch"), "control": ((control or {}).get("best") or {}).get("epoch")}
    for key, label, color, marker in SERIES:
        if ep.get(key) is not None and np.isfinite(ep[key]):
            label = f"{label}, эп. {int(ep[key])}"
        dy = {"start": 0.22, "main": 0.0, "control": -0.22}[key]
        for k, n in enumerate(names):
            e = T[n]["start"] if key == "start" else T[n]["e7"] if key == "main" else (C.get(n) or {}).get("e7")
            if not e or not np.isfinite(e.get("foF2_med", np.nan)):
                continue
            yy = y[k] + dy
            lo, hi = e["foF2_ci"]
            if np.isfinite(lo) and np.isfinite(hi):
                ax[0].plot([lo, hi], [yy, yy], color=color, lw=1.6, solid_capstyle="round", zorder=2)
            kw = dict(marker=marker, ms=6, color=color, mec=INK, mew=0.6, ls="none", zorder=3)
            ax[0].plot([e["foF2_med"]], [yy], label=label if k == 0 else None, **kw)
            ax[1].plot([100 * e["gross_share"]], [yy], **kw)
    ax[0].set_xscale("log")
    ticks = [0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    ax[0].xaxis.set_major_locator(FixedLocator(ticks)); ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax[0].axvline(0.11, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax[0].text(0.112, y[0] + 0.55, "шаг решётки 0,11 МГц", color=INK2, fontsize=7, va="bottom")
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax[0].set_xlabel("медиана |ΔfoF2|, МГц (95 %, бутстреп по суткам)", fontsize=8, color=INK)
    ax[1].set_xlabel("грубых расхождений, %", fontsize=8, color=INK)
    ax[0].set_yticks(y); ax[0].set_yticklabels([SET_RU.get(n, n) for n in names], fontsize=8, color=INK)
    ax[0].set_ylim(y.min() - 0.6, y.max() + 0.9)
    for a_ in ax:
        a_.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        a_.tick_params(axis="x", labelsize=7, colors=INK2, length=0); a_.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            a_.spines[side].set_visible(False)
        a_.spines["bottom"].set_color(GRID)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=8, handletextpad=0.3, columnspacing=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return out


def fmt_ci(ci, nd=3) -> str:
    return f"[{ci[0]:.{nd}f}; {ci[1]:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="u_lognorm")
    ap.add_argument("--control", default="u_base")
    ap.add_argument("--out", default=str(E7 / "report.json"), help="куда писать сводку")
    ap.add_argument("--fig", default=str(ROOT / "figures/e7_sources.png"), help="рисунок по наборам; '' — без рисунка")
    a = ap.parse_args()
    m, c = load(a.main), load(a.control)
    sb = load("start")["bench"]
    res = {"main": a.main, "control": a.control, "best_epoch_main": (m["best"] or {}).get("epoch"),
           "best_epoch_control": (c["best"] or {}).get("epoch"), "hypotheses": hypotheses(m, c, sb)}
    for name, run in ((a.main, m), (a.control, c)):
        if not run["test"]:
            continue
        print(f"\n### {name}: до (сеть статьи) и после дообучения, тестовые наборы\n")
        print("| набор | N | до: медиана \\|ΔfoF2\\|, МГц [95 %] | после [95 %] | после − до [95 %] | грубых до / после | контур до / после (N) |")
        print("|---|---:|---|---|---|---|---|")
        for k, e in run["test"].items():
            s, f, p = e["start"], e["e7"], e["paired"]
            print(f"| {k} | {f['n_pairs']} | {s['foF2_med']:.3f} {fmt_ci(s['foF2_ci'])} | {f['foF2_med']:.3f} {fmt_ci(f['foF2_ci'])} | "
                  f"{p['d_med']:+.3f} [{p['d_med_ci'][0]:+.3f}; {p['d_med_ci'][1]:+.3f}] | {s['gross_share']:.1%} / {f['gross_share']:.1%} | "
                  f"{s.get('gate_rejected', '—')} / {f.get('gate_rejected', '—')} ({f.get('gate_n', '—')}) |")
    print("\n### Гипотезы\n")
    for h, v in res["hypotheses"].items():
        print(f"- **{h}**: {verdict(v.get('ok'))} — " + json.dumps({k: v[k] for k in v if k not in ('ok', 'per_set', 'sets')},
                                                                     ensure_ascii=False, default=float)[:600])
    out = Path(a.out)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n→", out)
    if m["test"] and a.fig:
        print("→", figure(m, c, Path(a.fig)))


if __name__ == "__main__":
    main()
