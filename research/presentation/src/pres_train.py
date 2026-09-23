# -*- coding: utf-8 -*-
"""Кривые обучения ВЗ-модели и сравнение восстановленных характеристик с ARTIST."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "research/presentation/fig"
RUNS = {"baseline": ("без онтологии", "#888"), "hinge": ("онтология, hinge", "#d98b00"),
        "lognorm": ("онтология, lognorm", "#1a7a3a"), "coords": ("+координатные каналы", "#7b3294")}
ARCH = ROOT / "local/runs_archive/round1/E1"


def curves():
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.1), constrained_layout=True)
    fig.suptitle("Обучение ВЗ-модели: онтология в лоссе не стоит точности, но на порядок снижает нарушения физики",
                 fontsize=13, fontweight="bold")
    spec = [("val/CE", "кросс-энтропия на валидации", None),
            ("val/IoU_F2", "перекрытие следа F2 (IoU)", None),
            ("val/foF2_med", "медиана |ΔfoF2|, МГц", None),
            ("val/logic_total", "нарушения физики L_logic (лог. шкала)", "log")]
    for ax, (col, title, sc) in zip(axes, spec):
        for r, (lab, c) in RUNS.items():
            f = ARCH / r / "metrics.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            d = d[d.epoch.notna()]
            if col in d:
                ax.plot(d.epoch, d[col], "-o", ms=3.4, lw=1.7, color=c, label=lab)
        ax.set_xlabel("эпоха"); ax.set_title(title, fontsize=10, fontweight="bold"); ax.grid(alpha=.3)
        if sc:
            ax.set_yscale(sc)
    axes[0].legend(fontsize=8, loc="best")
    axes[2].axhline(.15, color="#c0392b", ls="--", lw=1.2)
    axes[2].text(.5, .1445, "порог критерия S1: 0.15 МГц", fontsize=8, color="#c0392b", va="top")
    axes[3].text(.05, .05, "разрыв ×4.6–6.1\nпри равной точности", transform=axes[3].transAxes,
                 fontsize=8.5, color="#1a7a3a", va="bottom",
                 bbox=dict(boxstyle="round,pad=.35", fc="#eefaf0", ec="#1a7a3a"))
    fig.savefig(OUT / "train_curves.png", dpi=145, bbox_inches="tight"); plt.close(fig)


def artist_compare():
    f = ROOT / "runs/E1/lognorm_30ep/val_readouts.csv"
    if not f.exists():
        f = ARCH / "lognorm/val_readouts.csv"
    d = pd.read_csv(f)
    pairs = [("foF2", "МГц", .5), ("foF1", "МГц", .8), ("foE", "МГц", .5), ("hF", "км", 80)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)
    fig.suptitle("Наша разметка против ARTIST: восстановленные характеристики на валидации",
                 fontsize=13, fontweight="bold")
    for ax, (n, unit, lim) in zip(axes, pairs):
        a, b = d.get(f"{n}_artist"), d.get(f"{n}_pred")
        if a is None or b is None:
            ax.axis("off"); continue
        m = np.isfinite(a) & np.isfinite(b)
        ax.hexbin(a[m], b[m], gridsize=45, cmap="viridis", bins="log", mincnt=1)
        lo, hi = np.nanpercentile(a[m], [.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "--", color="#c0392b", lw=1.4)
        e = (b[m] - a[m])
        ax.set_xlabel(f"ARTIST, {unit}"); ax.set_ylabel(f"наша модель, {unit}")
        ax.set_title(f"{n}: n = {int(m.sum())}\nмедиана |Δ| = {np.median(np.abs(e)):.3g} {unit}, "
                     f"смещение {np.median(e):+.3g}", fontsize=9.5, fontweight="bold")
        ax.grid(alpha=.25)
    fig.savefig(OUT / "artist_compare.png", dpi=145, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    curves(); artist_compare(); print("готово: train_curves.png, artist_compare.png")
