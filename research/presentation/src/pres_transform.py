# -*- coding: utf-8 -*-
"""Схема пересчёта вертикального следа в наклонный: геометрия, формулы, реальный пример."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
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


def geometry_panel(ax):
    R, h = 6371.0, 300.0
    D = 2000.0                                   # для наглядности рисуем длинную трассу
    th = (D / 2) / R
    ax.set_aspect("equal"); ax.axis("off")
    a = np.linspace(-th * 1.9, th * 1.9, 400)
    ax.plot(R * np.sin(a), R * np.cos(a) - R, color="#8B6F47", lw=2.5, zorder=2)
    ax.fill_between(R * np.sin(a), R * np.cos(a) - R, -400, color="#d9cbb3", zorder=1)
    for hh, c, lab in ((h, "#4a90d9", "слой отражения, h′"),):
        ax.plot((R + hh) * np.sin(a), (R + hh) * np.cos(a) - R, color=c, lw=1.6, ls="--", zorder=2)
        ax.text((R + hh) * np.sin(a[-1]) * .55, (R + hh) * np.cos(a[-1]) - R + 38, lab,
                fontsize=8.5, color=c, ha="center")
    Tx = np.array([-R * np.sin(th), R * np.cos(th) - R])
    Rx = np.array([R * np.sin(th), R * np.cos(th) - R])
    Ap = np.array([0.0, h])
    for p, lab, dx in ((Tx, "Tx", -70), (Rx, "Rx", 55)):
        ax.plot(*p, "^", ms=11, color="black", zorder=4)
        ax.text(p[0] + dx, p[1] - 105, lab, fontsize=10, fontweight="bold", ha="center")
    for p in (Tx, Rx):
        ax.plot([p[0], Ap[0]], [p[1], Ap[1]], color="#c0392b", lw=1.8, zorder=3)
    ax.plot(*Ap, "o", ms=7, color="#c0392b", zorder=4)
    ax.plot([0, 0], [0, h], color="#7b3294", lw=1.6, ls=":", zorder=3)
    ax.text(14, h * .5, "h′\nвертикальный\nэквивалент", fontsize=8, color="#7b3294", va="center")
    ax.plot([0, 0], [-R * .045, 0], color="#555", lw=.9, ls=":")
    ax.add_patch(Arc((0, -R), 2 * (R + h) * .62, 2 * (R + h) * .62, angle=90,
                     theta1=-np.degrees(th), theta2=0, color="#1a7a3a", lw=1.4))
    ax.text(R * np.sin(th) * .33, (R + h) * .62 - R + 92, "θ = D/2R", fontsize=9, color="#1a7a3a")
    ax.annotate("", xy=Ap, xytext=Tx, arrowprops=dict(arrowstyle="-", color="none"))
    ax.text(Tx[0] * .52, Tx[1] + 118, "φ₀", fontsize=11, color="#c0392b", fontweight="bold")
    ax.set_xlim(-R * np.sin(th) * 1.35, R * np.sin(th) * 1.35); ax.set_ylim(-330, h * 1.55)
    ax.set_title("Треугольник Брейта–Тьюва на сферической Земле", fontsize=10, fontweight="bold")


def main():
    fv, hv, name = vertical_trace()
    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.85, 1], width_ratios=[1, 1.2, 1.2],
                          hspace=.30, wspace=.26, left=.05, right=.985, top=.90, bottom=.05)
    fig.suptitle("Как вертикальная ионограмма превращается в наклонную: одна ионосфера — семейство трасс",
                 fontsize=13.5, fontweight="bold", y=.965)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(fv, hv, "o-", ms=3, lw=1.6, color="#1f4e79")
    ax.set_xlabel("частота f, МГц"); ax.set_ylabel("действующая высота h′, км")
    ax.set_title(f"1. Вертикальный след F2\nполилиния ARTIST, {name[:12]}", fontsize=10, fontweight="bold")
    ax.grid(alpha=.3); ax.set_ylim(bottom=0)
    ax.annotate("foF2", xy=(fv[-1], hv[-1]), xytext=(fv[-1] - 1.4, hv[-1] * .70), fontsize=9.5,
                color="#c0392b", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#c0392b"))

    geometry_panel(fig.add_subplot(gs[0, 1]))

    ax = fig.add_subplot(gs[0, 2])
    for D, col, dy in ((430, "#1a7a3a", -.09), (1000, "#d98b00", -.09), (2000, "#c0392b", -.09)):
        fo, Po = obs.oblique_transform(fv, hv, D, 1, "spherical")
        if len(fo):
            ax.plot(fo, Po, "-", lw=2.2, color=col, label=f"D = {D} км")
            k = int(np.argmax(fo))
            ax.plot(fo[k], Po[k], "o", ms=7, color=col)
            ax.annotate(f"МПЧ {fo[k]:.1f} МГц", xy=(fo[k], Po[k]),
                        xytext=(fo[k] - 3.4, Po[k] + (Po.max() - Po.min()) * dy),
                        fontsize=8.5, color=col, fontweight="bold")
    ax.set_xlabel("частота f, МГц"); ax.set_ylabel("групповой путь P′, км")
    ax.set_title("3. Наклонные следы ТОЙ ЖЕ ионосферы\nдля разных дальностей", fontsize=10, fontweight="bold")
    ax.grid(alpha=.3); ax.legend(fontsize=8.5, loc="lower right"); ax.margins(y=.16)

    axf = fig.add_subplot(gs[1, :]); axf.axis("off")
    axf.add_patch(FancyBboxPatch((.005, .02), .99, .96, boxstyle="round,pad=0.015",
                                 fc="#f4f4f0", ec="#bbb", transform=axf.transAxes))
    axf.text(.5, .88, "2. Пересчёт точка в точку: теорема эквивалентности Мартына + геометрия Брейта–Тьюва",
             transform=axf.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold")
    axf.text(.5, .60, r"$\theta=\dfrac{D/n}{2R}$        "
                      r"$\tan\Delta=\dfrac{\cos\theta-R/(R+h')}{\sin\theta}$        "
                      r"$\sin\varphi_0=\dfrac{R\cos\Delta}{R+h'}$        "
                      r"$\bf{f_{нз}=f_{в}\cdot\sec\varphi_0}$        "
                      r"$P'=2n\sqrt{R^2+(R+h')^2-2R(R+h')\cos\theta}$",
             transform=axf.transAxes, ha="center", va="center", fontsize=13)
    axf.text(.5, .20, "Каждая точка (f_в, h′) даёт точку (f_нз, P′). Немонотонность f_нз(f_в) сама порождает нижний и верхний лучи и «нос» МПЧ.\n"
                      "Точки с Δ < 0 отбрасываются — вершина за горизонтом; поэтому на дальних трассах E-мода исчезает сама, без специального правила.\n"
                      "Поправка на кривизну слоя не вводится (k = 1): синтетический мир самосогласован.",
             transform=axf.transAxes, ha="center", va="center", fontsize=9, linespacing=1.7)
    fig.savefig(OUT / "transform_vz_nz.png", dpi=145, bbox_inches="tight"); plt.close(fig)
    print("готово: transform_vz_nz.png")


if __name__ == "__main__":
    main()
