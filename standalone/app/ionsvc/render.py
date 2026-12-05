"""render.py — рисунок результата «как у дигизонда»: эхо, разметка сети, следы эталона, профиль,
таблица характеристик (сеть | эталон | Δ), МПЧ(D) и вердикт онтологии. PNG для страницы и выгрузки.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import to_rgba                 # noqa: E402

from pyon import canon, scaler                        # noqa: E402

LAYER_COLORS = {"F2": "#1f4e9c", "F1": "#7b3fa0", "E": "#c4561a", "Es": "#b8186b"}
ROWS = [("foF2", "foF2", "МГц"), ("foF1", "foF1", "МГц"), ("foE", "foE", "МГц"), ("foEs", "foEs", "МГц"),
        ("fmin", "fmin", "МГц"), ("fxI", "fxI", "МГц"), ("hF", "h′F", "км"), ("hF2", "h′F2", "км"),
        ("hE", "h′E", "км"), ("hEs", "h′Es", "км"), ("hmF2", "hmF2", "км"), ("hmF1", "hmF1", "км"),
        ("hmE", "hmE", "км"), ("MUF3000", "MUF(3000)F2", "МГц"), ("M3000F2", "M(3000)F2", "")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def fmt(v, unit: str) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "—"
    return f"{v:.0f}" if unit == "км" else f"{v:.2f}"


def delta(a, b, unit: str) -> str:
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (a, b)):
        return ""
    d = a - b
    return f"{d:+.0f}" if unit == "км" else f"{d:+.2f}"


def table_rows(chars: dict, ref: dict | None):
    out = []
    for key, label, unit in ROWS:
        a = chars.get(key, float("nan"))
        b = (ref or {}).get(key, float("nan"))
        out.append({"key": key, "label": label, "unit": unit, "model": fmt(a, unit), "ref": fmt(b, unit),
                    "delta": delta(a, b, unit), "model_value": a if isinstance(a, float) and math.isfinite(a) else None,
                    "ref_value": b if isinstance(b, float) and math.isfinite(b) else None})
    return out


def figure(s, res: dict, path: Path, dpi: int = 120) -> Path:
    chars, pm = res["chars_final"], res["pm_final"]
    fig = plt.figure(figsize=(14, 8.2), dpi=dpi)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 3.5], height_ratios=[1, 0.16], wspace=0.13, hspace=0.16,
                          left=0.02, right=0.985, top=0.9, bottom=0.05)
    ax = fig.add_subplot(gs[0, 1])
    ax_t = fig.add_subplot(gs[:, 0]); ax_t.axis("off")
    ax_m = fig.add_subplot(gs[1, 1]); ax_m.axis("off")

    # --- заголовок
    where = " · ".join(v for v in [f"{s.station_name} ({s.station})" if s.station_name else s.station,
                                   (s.time or "").replace("T", " ")[:16] + (" UT" if s.time else ""), s.source] if v)
    fig.text(0.02, 0.955, where or s.name, fontsize=14, weight="bold", color="#1b1b1b")
    onto = res.get("onto")
    if onto is None:
        verdict, vcol = "онтология не подключена", "#777777"
    elif not onto["hygiene_ok"]:
        verdict, vcol = "онтология: сцена не прошла гигиену — " + "; ".join(sorted(set(onto["hygiene"])))[:90], "#a61b1b"
    elif not onto["violations"]:
        verdict, vcol = "онтология: разметка согласована (нарушений нет)", "#1d7a35"
    else:
        codes = sorted({m.split(":")[0] for m in onto["violations"]})
        rep = (res.get("repair") or {}).get("applied")
        verdict = f"онтология: нарушения {', '.join(codes)}" + (f" → исправлено: {rep}" if rep else " → исправить не удалось")
        vcol = "#b36b00" if rep else "#a61b1b"
    fig.text(0.02, 0.925, verdict, fontsize=10.5, color=vcol, weight="bold")
    fig.text(0.985, 0.955, f"онтология {onto['version']}" if onto else "", fontsize=8, color="#777", ha="right")

    # --- эхо (исходное разрешение, иначе — каноническая матрица)
    fmax = 15.0
    if s.points is not None and len(s.points["f"]):
        P = s.points
        fmax = float(min(16.0, max(6.0, np.nanpercentile(P["f"], 99.5) + 1.0)))
        for pol, col in ((0, "#d62728"), (1, "#2ca02c")):
            k = P["pol"] == pol
            if k.any():
                rgba = np.array([to_rgba(col)] * int(k.sum()))
                rgba[:, 3] = 0.18 + 0.72 * np.clip(P["v"][k], 0, 1)
                ax.scatter(P["f"][k], P["h"][k], s=4.5, c=rgba, linewidths=0, rasterized=True, zorder=2)
    else:
        img = np.zeros((canon.NH, canon.NF, 4))
        for pol, col in ((0, "#d62728"), (1, "#2ca02c")):
            c = to_rgba(col)
            a = s.x[pol].astype(float) / 255
            for ch in range(3):
                img[..., ch] = np.where(a > img[..., 3], c[ch], img[..., ch])
            img[..., 3] = np.maximum(img[..., 3], a * 0.9)
        ax.imshow(img, origin="lower", aspect="auto", extent=[canon.F_MIN, canon.F_MAX, canon.H_MIN, canon.H_MAX],
                  interpolation="nearest", zorder=2)

    # --- разметка сети: полупрозрачные ячейки и центральные линии следов
    df_, dh_ = canon.f_axis[1] - canon.f_axis[0], canon.h_axis[1] - canon.h_axis[0]
    for cls, col in LAYER_COLORS.items():
        ci = canon.CLASSES.index(cls)
        m = pm == ci
        if not m.any():
            continue
        over = np.zeros((canon.NH, canon.NF, 4)); over[m] = to_rgba(col, 0.22)
        ax.imshow(over, origin="lower", aspect="auto", interpolation="nearest", zorder=3,
                  extent=[canon.F_MIN - df_ / 2, canon.F_MAX + df_ / 2, canon.H_MIN - dh_ / 2, canon.H_MAX + dh_ / 2])
        fq, hv = scaler.trace_from_mask(pm, ci)
        if len(fq):
            ax.plot(fq, hv, "-", color=col, lw=2.4, zorder=5, label=f"сеть: {cls}")
    # --- следы эталона
    for layer, (fq, hv) in (s.ref_traces or {}).items():
        if len(fq):
            ax.plot(fq, hv, ":", color="black", lw=1.3, marker=".", ms=3, zorder=6,
                    label=f"{(s.reference_name or 'эталон').split(' ')[0]}: {layer}")
    # --- профиль fp(h) сети (истинная высота)
    fp = res.get("fp")
    if fp is not None and np.isfinite(fp).sum() > 3:
        ax.plot(fp, canon.h_axis, "-", color="#111111", lw=1.8, zorder=7, label="профиль сети fp(h), истинная высота")
    if s.ref_profile is not None:
        ax.plot(s.ref_profile[0], s.ref_profile[1], "--", color="#555555", lw=1.2, zorder=6, label="профиль эталона")
    # --- метки критических частот
    for key, col in (("foF2", LAYER_COLORS["F2"]), ("foF1", LAYER_COLORS["F1"]), ("foE", LAYER_COLORS["E"]),
                     ("foEs", LAYER_COLORS["Es"]), ("fxI", "#2ca02c")):
        v = chars.get(key)
        if isinstance(v, float) and math.isfinite(v):
            ax.axvline(v, ymin=0, ymax=0.045, color=col, lw=2.2, zorder=8)
            ax.text(v, canon.H_MIN + 0.055 * (canon.H_MAX - canon.H_MIN), key, color=col, fontsize=8,
                    ha="center", va="bottom", zorder=8, weight="bold")
    ax.set_xlim(canon.F_MIN, fmax); ax.set_ylim(canon.H_MIN, canon.H_MAX)
    ax.set_xticks(np.arange(math.ceil(canon.F_MIN), math.floor(fmax) + 1))
    ax.set_yticks(np.arange(100, 701, 50), minor=True); ax.set_yticks(np.arange(100, 701, 100))
    ax.grid(which="major", color="#c9ced6", lw=0.7, zorder=0); ax.grid(which="minor", color="#e6e9ee", lw=0.5, zorder=0)
    ax.set_xlabel("Частота, МГц"); ax.set_ylabel("Действующая высота h′, км")
    ax.tick_params(labelsize=9)
    h, l = ax.get_legend_handles_labels()
    if h:
        ax.legend(h, l, loc="upper right", fontsize=7.5, framealpha=0.92, ncol=2)
    for sp in ax.spines.values():
        sp.set_color("#7a8291")

    # --- таблица характеристик
    rows = table_rows(chars, s.reference)
    has_ref = s.reference is not None
    y = 0.985
    ax_t.text(0.0, y, "Характеристика", fontsize=9, weight="bold", transform=ax_t.transAxes)
    ax_t.text(0.64, y, "сеть", fontsize=9, weight="bold", ha="right", transform=ax_t.transAxes)
    if has_ref:
        ax_t.text(0.85, y, (s.reference_name or "эталон").split(" ")[0], fontsize=9, weight="bold", ha="right", transform=ax_t.transAxes)
        ax_t.text(0.99, y, "Δ", fontsize=9, weight="bold", ha="right", transform=ax_t.transAxes)
    for k, r in enumerate(rows):
        yy = y - 0.04 * (k + 1)
        if k % 2 == 0:
            ax_t.add_patch(plt.Rectangle((0, yy - 0.012), 1.0, 0.038, transform=ax_t.transAxes, color="#f1f3f6", zorder=0))
        ax_t.text(0.0, yy, f"{r['label']}" + (f", {r['unit']}" if r["unit"] else ""), fontsize=9, transform=ax_t.transAxes)
        ax_t.text(0.64, yy, r["model"], fontsize=9.5, ha="right", family="DejaVu Sans Mono", transform=ax_t.transAxes, weight="bold")
        if has_ref:
            ax_t.text(0.85, yy, r["ref"], fontsize=9.5, ha="right", family="DejaVu Sans Mono", transform=ax_t.transAxes, color="#444")
            ax_t.text(0.99, yy, r["delta"], fontsize=8.5, ha="right", family="DejaVu Sans Mono", transform=ax_t.transAxes, color="#666")
    yy = y - 0.04 * (len(rows) + 1.6)
    import textwrap
    info = [f"f_B = {s.gyro:.3f} МГц ({s.gyro_src})", f"модель: {res.get('model_name', '')}"] + list(s.notes[:3])
    lines = [w for line in info for w in textwrap.wrap(line, 58)][:11]
    for k, line in enumerate(lines):
        ax_t.text(0.0, yy - 0.027 * k, line, fontsize=7, color="#555", transform=ax_t.transAxes)

    # --- МПЧ(D)
    D = scaler.MUF_DISTANCES
    ax_m.text(0.0, 0.72, "D, км", fontsize=9, weight="bold", transform=ax_m.transAxes)
    ax_m.text(0.0, 0.25, "МПЧ(D), МГц", fontsize=9, weight="bold", transform=ax_m.transAxes)
    for k, d in enumerate(D):
        xx = 0.20 + k * 0.1
        ax_m.text(xx, 0.72, str(d), fontsize=9, ha="right", transform=ax_m.transAxes)
        ax_m.text(xx, 0.25, fmt(chars.get(f"MUF{d}"), "МГц"), fontsize=9.5, ha="right", family="DejaVu Sans Mono",
                  weight="bold", transform=ax_m.transAxes)
    fig.text(0.985, 0.012, " + ".join(s.files)[:140], fontsize=7, color="#888", ha="right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path
