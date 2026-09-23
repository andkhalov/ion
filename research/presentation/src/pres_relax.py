# -*- coding: utf-8 -*-
"""Схема релаксации: как дискретное пороговое правило переходит по невязке в дифференцируемую форму."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/presentation/fig"
RED, GREEN, BLUE, GREY = "#c0392b", "#1a7a3a", "#1f4e79", "#666"


def curves():
    """Три панели: дискретное правило → невязка → две релаксации."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    fig.subplots_adjust(left=.055, right=.985, top=.86, bottom=.15, wspace=.28)
    hF2, beta = 320.0, 2.0
    hE = np.linspace(180, 420, 600)
    marg, tau = 20.0, 100.0
    v = (hE - hF2 + marg) / tau

    ax = axes[0]
    ax.step(hE, (v > 0).astype(float), where="mid", color=RED, lw=3)
    ax.set_xlabel("высота слоя E, км", fontsize=15)
    ax.set_ylabel("нарушено?", fontsize=15)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["нет", "да"], fontsize=14)
    ax.set_title("правило SHACL: да / нет", fontsize=17, fontweight="bold")
    ax.tick_params(labelsize=13); ax.grid(alpha=.3)
    ax.text(.5, .55, "градиента нет", transform=ax.transAxes, ha="center", fontsize=16,
            color=RED, fontweight="bold")

    ax = axes[1]
    ax.plot(hE, v, color=BLUE, lw=3)
    ax.axhline(0, color=GREY, lw=1.4, ls="--")
    ax.fill_between(hE, 0, v, where=v > 0, color=RED, alpha=.18)
    ax.set_xlabel("высота слоя E, км", fontsize=15)
    ax.set_ylabel("невязка  v", fontsize=15)
    ax.set_title("невязка: насколько нарушено", fontsize=17, fontweight="bold")
    ax.tick_params(labelsize=13); ax.grid(alpha=.3)

    ax = axes[2]
    vv = np.linspace(-1.6, 1.6, 600)
    ax.plot(vv, (vv > 0).astype(float), color=RED, lw=2.4, ls=":", label="дискретное правило")
    ax.plot(vv, np.maximum(0, vv), color=GREEN, lw=3.2, label="hinge:  max(0, v)")
    ax.plot(vv, np.log1p(np.exp(beta * vv)) / beta, color=BLUE, lw=3.2,
            label="lognorm:  softplus(v)")
    ax.axvline(0, color=GREY, lw=1.4, ls="--")
    ax.set_xlabel("невязка  v", fontsize=15); ax.set_ylabel("штраф", fontsize=15)
    ax.set_title("две релаксации", fontsize=17, fontweight="bold")
    ax.tick_params(labelsize=13); ax.grid(alpha=.3); ax.legend(fontsize=14, loc="upper left")
    fig.savefig(OUT / "relax_curves.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def box(ax, x, y, w, h, t, fc, fs=16, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.014", fc=fc, ec="none", zorder=2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold", zorder=3, linespacing=1.5)


def layers():
    """Три слоя релаксации и правила детача."""
    fig, ax = plt.subplots(figsize=(18, 8.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .965, "Три слоя релаксации", ha="center", fontsize=23, fontweight="bold")

    y, h, w = .555, .30, .29
    для = [(.02, BLUE, "1 · заземление",
            "логиты сети → величины,\nкоторые меряет измеритель:\nприсутствие слоя, его высота,\nкритическая частота"),
           (.355, GREEN, "2 · атомы",
            "каждое неравенство методики\n→ невязка v → штраф pen(v);\nправило выполнено —\nштраф ноль"),
           (.69, "#7b3294", "3 · связки",
            "«и» → сумма штрафов;\n«для всех столбцов» →\nсреднее с весом\nприсутствия")]
    for x, col, ttl, body in для:
        box(ax, x, y, w, h, "", col)
        ax.text(x + w / 2, y + h - .052, ttl, ha="center", va="center", fontsize=18,
                color="white", fontweight="bold")
        ax.text(x + w / 2, y + h * .40, body, ha="center", va="center", fontsize=14.5,
                color="white", linespacing=1.7)
    for x in (.315, .65):
        ax.add_patch(FancyArrowPatch((x, .705), (x + .035, .705), arrowstyle="-|>",
                                     mutation_scale=32, lw=3.4, color="#777", zorder=1))

    ax.add_patch(FancyBboxPatch((.02, .07), .96, .40, boxstyle="round,pad=.016",
                                fc="#fff5f5", ec=RED, lw=2.6))
    ax.text(.5, .418, "Два правила детача — без них обучение идёт не туда", ha="center",
            va="center", fontsize=18, color=RED, fontweight="bold")
    for x, t1, t2 in ((.27, "гейт присутствия отцеплен от градиента",
                       "иначе сеть «сотрёт» слой,\nчтобы правило про него\nперестало применяться"),
                      (.73, "опорная сторона неравенства отцеплена",
                       "иначе сеть раздувает эталон,\nа не исправляет нарушителя")):
        ax.text(x, .335, t1, ha="center", va="center", fontsize=15.5, color="#111", fontweight="bold")
        ax.text(x, .195, t2, ha="center", va="center", fontsize=14.5, color="#333", linespacing=1.7)
    ax.plot([.5, .5], [.105, .375], color=RED, lw=1.6, ls="--")
    fig.savefig(OUT / "relax_layers.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    curves(); layers(); print("готово: relax_curves.png, relax_layers.png")
