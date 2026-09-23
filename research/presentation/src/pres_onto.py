# -*- coding: utf-8 -*-
"""Схемы онтологии: ядро классов и трёхстадийная проверка. Минимум текста, крупные элементы."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/presentation/fig"
BLUE, VIOL, GREEN, RED, GREY = "#1f4e79", "#7b3294", "#1a7a3a", "#a83232", "#5a5a5a"


def box(ax, x, y, w, h, title, sub="", fc=BLUE, ts=17, ss=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.014", fc=fc, ec="none", zorder=2))
    cy = y + h / 2 + (h * .13 if sub else 0)
    ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=ts, color="white",
            fontweight="bold", zorder=3)
    if sub:
        ax.text(x + w / 2, y + h * .27, sub, ha="center", va="center", fontsize=ss,
                color="white", zorder=3, linespacing=1.5, alpha=.92)


def arrow(ax, p1, p2, label="", col="#444", fs=13, up=.022):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                 color=col, zorder=1))
    if label:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + up, label, ha="center", va="bottom",
                fontsize=fs, color=col, style="italic", fontweight="bold")


def classes():
    fig, ax = plt.subplots(figsize=(19, 9.5)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .955, "Ядро онтологии", ha="center", fontsize=24, fontweight="bold")
    ax.text(.5, .905, "107 классов · 35 объектных свойств · 17 форм SHACL",
            ha="center", fontsize=14, color="#666")

    # несущая цепочка
    y, h = .60, .16
    box(ax, .015, y, .215, h, "Ionogram", "вертикальная\nили наклонная", BLUE)
    box(ax, .285, y, .195, h, "Trace", "наблюдаемый\nслед", BLUE)
    box(ax, .535, y, .225, h, "PropagationMode", "чем этот след\nявляется", VIOL)
    box(ax, .815, y, .17, h, "Layer", "E · Es\nF1 · F2", "#b07fc7")
    arrow(ax, (.285, y + h / 2), (.233, y + h / 2))
    arrow(ax, (.483, y + h / 2), (.532, y + h / 2))
    arrow(ax, (.763, y + h / 2), (.812, y + h / 2))
    for x, lab in ((.259, "isTraceIn"), (.508, "denotes"), (.788, "reflectsFrom")):
        ax.text(x, y + h + .022, lab, ha="center", fontsize=13, color="#444",
                style="italic", fontweight="bold")

    # признаки моды
    box(ax, .40, .345, .585, .13, "", "", "#9a5fb5")
    ax.text(.6925, .450, "признаки моды — предмет всех проверок", ha="center", fontsize=14,
            color="white", fontweight="bold")
    ax.text(.6925, .393, "кратность  ·  нижний / верхний луч  ·  O или X  ·  МНЧ  ·  задержка",
            ha="center", va="center", fontsize=13.5, color="white")
    arrow(ax, (.6925, .598), (.6925, .480), "", VIOL)

    # характеристики
    box(ax, .015, .345, .355, .13, "", "", GREEN)
    ax.text(.1925, .450, "измеряемые характеристики", ha="center", fontsize=14,
            color="white", fontweight="bold")
    ax.text(.1925, .388, "foF2 · foF1 · foE · foEs · fxI · h′F · M3000F2\nи буквы РД: U, G",
            ha="center", va="center", fontsize=12.5, color="white", linespacing=1.7)
    arrow(ax, (.1225, .598), (.1225, .480), "", GREEN)

    # формы
    box(ax, .015, .10, .97, .195, "", "", RED)
    ax.text(.5, .258, "ФОРМЫ SHACL — что именно запрещено", ha="center", fontsize=16,
            color="white", fontweight="bold")
    cols = [("S1  порядок МНЧ по кратности", "S2  порядок задержки по кратности", "S3  парность лучей"),
            ("S4  задержка и высота отражения", "S5  два следа — одна мода", "S6  верхний луч позже нижнего"),
            ("V3  кратность задержки", "V4 · S7  пара O/X и гирочастота", "Q1–Q10  характеристики и буквы РД")]
    for k, col in enumerate(cols):
        x = .07 + k * .315
        for j, t in enumerate(col):
            ax.text(x, .205 - j * .038, t, ha="left", fontsize=13, color="white")
    for x in (.1225, .5, .6925):
        arrow(ax, (x, .345), (x, .298), "", RED)
    ax.text(.5, .045, "Формы не описывают ионосферу — они отсекают интерпретации, которых в ней быть не может",
            ha="center", fontsize=15, color=RED, style="italic", fontweight="bold")
    fig.savefig(OUT / "onto_classes.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(18, 5.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .93, "Почему нельзя просто «прогнать SHACL»", ha="center", fontsize=22, fontweight="bold")
    st = [(.015, "1\nГигиена графа", "канонические литералы,\nпривязка следов,\nзамкнутость перечислений", GREY),
          (.35, "2\nЗамыкание OWL 2 RL", "без этого шага формы\nМОЛЧА пропускают\nнарушения", BLUE),
          (.685, "3\nФормы SHACL", "Violation — невозможно\nWarning — подозрительно", RED)]
    for x, title, body, col in st:
        box(ax, x, .45, .30, .27, title, "", col, 19)
        ax.text(x + .15, .35, body, ha="center", va="top", fontsize=14, color="#333", linespacing=1.6)
    for x in (.325, .66):
        arrow(ax, (x, .585), (x + .022, .585))
    ax.text(.5, .07, "Итог: сцена либо согласована с методикой, либо названо конкретное нарушенное правило",
            ha="center", fontsize=15, color=GREEN, fontweight="bold")
    fig.savefig(OUT / "onto_pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    classes(); pipeline(); print("готово: onto_classes.png, onto_pipeline.png")
