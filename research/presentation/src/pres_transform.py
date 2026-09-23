# -*- coding: utf-8 -*-
"""Схема пересчёта вертикального следа в наклонный: геометрия, формулы, реальный пример."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pyon import digi_formats as dfm, oblique_synth as obs                    # noqa: E402

OUT = ROOT / "research/presentation/fig"
SAO = ROOT / "data/RSF-samples-w-img-n-sao-n-dft/scaled"


def vertical_trace():
    """Реальная полилиния F2 из SAO: частоты F2o_freq и действующие высоты F2o_vh."""
    import numpy as np
    for f in sorted(SAO.glob("*.SAO")):
        sao = dfm.read_sao(f)
        fv = np.asarray(sao.get("F2o_freq", []), float)
        hv = np.asarray(sao.get("F2o_vh", []), float)
        ok = np.isfinite(fv) & np.isfinite(hv) & (hv > 50) & (fv > .5)
        if ok.sum() > 10:
            return fv[ok], hv[ok], f.stem
    raise SystemExit("нет подходящего SAO")


def geometry_panel(ax, h_mark, f_mark):
    """Геометрия: та же h′, что отмечена на левой панели, даёт угол φ₀."""
    R, h, D = 6371.0, h_mark, 2000.0
    th = (D / 2) / R
    ax.set_aspect("equal"); ax.axis("off")
    a = np.linspace(-th * 1.9, th * 1.9, 400)
    ax.plot(R * np.sin(a), R * np.cos(a) - R, color="#8B6F47", lw=3, zorder=2)
    ax.fill_between(R * np.sin(a), R * np.cos(a) - R, -420, color="#e6dcc8", zorder=1)
    ax.plot((R + h) * np.sin(a), (R + h) * np.cos(a) - R, color="#4a90d9", lw=2, ls="--", zorder=2)
    Tx = np.array([-R * np.sin(th), R * np.cos(th) - R])
    Rx = np.array([R * np.sin(th), R * np.cos(th) - R])
    Ap = np.array([0.0, h])
    for p_ in (Tx, Rx):
        ax.plot(*p_, "^", ms=17, color="black", zorder=4)
        ax.plot([p_[0], Ap[0]], [p_[1], Ap[1]], color="#c0392b", lw=2.6, zorder=3)
    ax.plot(*Ap, "o", ms=11, color="#1f4e79", zorder=5)
    ax.plot([0, 0], [0, h], color="#1f4e79", lw=2, ls=":", zorder=3)
    ax.text(30, h * .45, "h′", fontsize=19, color="#1f4e79", va="center", fontweight="bold")
    ax.text(Tx[0] * .46, Tx[1] + 150, "φ₀", fontsize=20, color="#c0392b", fontweight="bold")
    ax.set_xlim(-R * np.sin(th) * 1.18, R * np.sin(th) * 1.18); ax.set_ylim(-380, h * 1.45)


def main():
    fv, hv, _ = vertical_trace()
    k = int(len(fv) * .72)                                    # опорная точка, которую прослеживаем
    fm, hm = float(fv[k]), float(hv[k])
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2),
                             gridspec_kw=dict(width_ratios=[1, 1.1, 1.1], wspace=.34))
    fig.subplots_adjust(left=.058, right=.985, top=.88, bottom=.13)

    ax = axes[0]
    ax.plot(fv, hv, "-", lw=2.4, color="#1f4e79")
    ax.plot(fm, hm, "o", ms=13, color="#c0392b", zorder=5)
    ax.set_xlabel("частота, МГц", fontsize=15); ax.set_ylabel("действующая высота h′, км", fontsize=15)
    ax.set_title("вертикальная ионограмма", fontsize=17, fontweight="bold")
    ax.tick_params(labelsize=13); ax.grid(alpha=.3); ax.set_ylim(bottom=0)

    geometry_panel(axes[1], hm, fm)
    axes[1].set_title("геометрия трассы", fontsize=17, fontweight="bold")

    ax = axes[2]
    for D, col in ((430, "#1a7a3a"), (1000, "#d98b00"), (2000, "#c0392b")):
        fo, Po = obs.oblique_transform(fv, hv, D, 1, "spherical")
        if not len(fo):
            continue
        ax.plot(fo, Po, "-", lw=2.6, color=col, label=f"{D} км")
        j = int(np.argmin(np.abs(fv[:len(fo)] - fm))) if len(fo) >= len(fv) else \
            int(np.argmin(np.abs(np.linspace(fv[0], fv[-1], len(fo)) - fm)))
        ax.plot(fo[j], Po[j], "o", ms=12, color=col, mec="white", mew=1.8, zorder=5)
    ax.set_xlabel("частота, МГц", fontsize=15); ax.set_ylabel("групповой путь P′, км", fontsize=15)
    ax.set_title("наклонные ионограммы той же ионосферы", fontsize=17, fontweight="bold")
    ax.tick_params(labelsize=13); ax.grid(alpha=.3)
    ax.legend(fontsize=14, title="дальность", title_fontsize=13, loc="lower right")

    for x in (.345, .627):                                    # стрелки между панелями
        fig.add_artist(FancyArrowPatch((x, .52), (x + .040, .52), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=40, lw=4, color="#777"))
    fig.savefig(OUT / "transform_vz_nz.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("готово: transform_vz_nz.png")


if __name__ == "__main__":
    main()
