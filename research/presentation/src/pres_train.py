# -*- coding: utf-8 -*-
"""Кривые обучения ВЗ-модели и сравнение восстановленных характеристик с ARTIST."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/presentation/fig"
RUNS = {"baseline": ("без онтологии", "#888"), "hinge": ("онтология, hinge", "#d98b00"),
        "lognorm": ("онтология, lognorm", "#1a7a3a"), "coords": ("+координатные каналы", "#7b3294")}
ARCH = ROOT / "local/runs_archive/round1/E1"


def curves():
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.6))
    fig.suptitle("Обучение ВЗ-модели: онтология в лоссе не стоит точности, но на порядок снижает нарушения физики",
                 fontsize=18, fontweight="bold", y=.99)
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
        ax.set_xlabel("эпоха", fontsize=13); ax.set_title(title, fontsize=15, fontweight="bold")
        ax.grid(alpha=.3); ax.tick_params(labelsize=11)
        if sc:
            ax.set_yscale(sc)
    axes[0].legend(fontsize=11, loc="best")
    axes[2].axhline(.15, color="#c0392b", ls="--", lw=1.2)
    axes[2].text(.5, .1445, "порог S1", fontsize=11, color="#c0392b", va="top")
    axes[3].text(.5, .06, "разрыв ×4.6–6.1", transform=axes[3].transAxes, ha="center",
                 fontsize=13, color="#1a7a3a", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=.4", fc="#eefaf0", ec="#1a7a3a"))
    fig.tight_layout(rect=(0, .01, 1, .93))
    fig.savefig(OUT / "train_curves.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def artist_compare():
    """Квадратные панели с РАВНЫМИ осями: смысл в том, что облако ложится на диагональ 45°."""
    f = ROOT / "runs/E1/lognorm_30ep/val_readouts.csv"
    if not f.exists():
        f = ARCH / "lognorm/val_readouts.csv"
    d = pd.read_csv(f)
    pairs = [("foF2", "МГц", (1.5, 12.5)), ("foF1", "МГц", (1.5, 7.5)),
             ("foE", "МГц", (0.8, 4.0)), ("hF", "км", (100, 500))]
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.6))
    fig.suptitle("Наша разметка против ARTIST: облако лежит на диагонали",
                 fontsize=17, fontweight="bold", y=.99)
    for ax, (n, unit, lim) in zip(axes, pairs):
        a, b = d.get(f"{n}_artist"), d.get(f"{n}_pred")
        m = np.isfinite(a) & np.isfinite(b)
        ax.hexbin(a[m], b[m], gridsize=42, cmap="viridis", bins="log", mincnt=1,
                  extent=(*lim, *lim))
        ax.plot(lim, lim, "-", color="#c0392b", lw=2, zorder=3)
        e = b[m] - a[m]
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")            # ровно 45°
        ax.set_xlabel(f"ARTIST, {unit}", fontsize=13)
        ax.set_ylabel(f"наша модель, {unit}", fontsize=13)
        ax.set_title(f"{n}\nмедиана |Δ| {np.median(np.abs(e)):.3g} {unit}",
                     fontsize=15, fontweight="bold")
        ax.tick_params(labelsize=11); ax.grid(alpha=.25)
    fig.tight_layout(rect=(0, .02, 1, .96))
    fig.savefig(OUT / "artist_compare.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    curves(); artist_compare(); print("готово: train_curves.png, artist_compare.png")
