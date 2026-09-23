# -*- coding: utf-8 -*-
"""Схемы онтологии для презентации: граф классов и трёхстадийный конвейер валидации."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "research/presentation/fig"
C_CLS, C_MODE, C_CHAR, C_SH = "#1f4e79", "#7b3294", "#1a7a3a", "#a83232"


def box(ax, x, y, w, h, text, fc, fs=9, tc="white", bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec="none", zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35)


def arrow(ax, p1, p2, label="", style="-|>", color="#555", fs=7.5, rad=0.0, off=(0, 0.012)):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=12, lw=1.1,
                                 color=color, connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + off[0], (p1[1] + p2[1]) / 2 + off[1], label, ha="center",
                va="bottom", fontsize=fs, color=color, style="italic", zorder=3)


def classes():
    fig, ax = plt.subplots(figsize=(14, 8.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .975, "Ядро онтологии: наблюдение → след → способ распространения → слой",
            ha="center", fontsize=13.5, fontweight="bold")
    ax.text(.5, .938, "107 классов, 35 объектных и 26 числовых свойств; здесь — несущая ось, на которой стоят все формы",
            ha="center", fontsize=9, color="#555")

    # верхний ряд: наблюдение → след → мода
    box(ax, .02, .775, .25, .105, "Ionogram\n— VerticalIonogram\n— ObliqueIonogram", C_CLS, 9.5)
    box(ax, .375, .795, .21, .068, "IonogramTrace\nнаблюдаемый след", C_CLS, 9.5)
    box(ax, .69, .775, .29, .105, "PropagationMode\nспособ распространения\n(что след означает)", C_MODE, 9.5)
    arrow(ax, (.375, .829), (.272, .829), "isTraceIn", rad=0, off=(0, .014))
    arrow(ax, (.586, .829), (.688, .829), "denotes", rad=0, off=(0, .014))

    # слева вниз: сеанс и характеристики
    box(ax, .02, .655, .25, .062, "SoundingSession\nстанция · время · гирочастота", "#4a7ab5", 8.6)
    arrow(ax, (.145, .775), (.145, .719), "", rad=0)
    box(ax, .02, .40, .30, .20,
        "CharacteristicDatum\nизмеряемая величина\n\n"
        "Char_foF2 · Char_foF1 · Char_foE\nChar_foEs · Char_fxI · Char_hF\nChar_hpF2 · Char_M3000F2\n\n"
        "DescriptiveLetter — буквы РД (U, G, …)\nAccuracyClass — класс точности", C_CHAR, 8.5, bold=False)
    arrow(ax, (.145, .655), (.145, .602), "describedBy", rad=0, off=(.085, .004))

    # справа вниз: признаки моды и слой
    box(ax, .69, .545, .29, .19, "", "#9a5fb5", 8.4)
    ax.text(.835, .715, "признаки моды", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.text(.835, .627, "hasHopCount — кратность (1, 2, …)\nhasRayType — нижний / верхний луч\n"
                        "hasMagnetoionicComponent — O / X\nhasMaximumObservedFrequency — МНЧ\n"
                        "hasDelay — задержка\nhasPathClass — тип трассы",
            ha="center", va="center", fontsize=8.3, color="white", linespacing=1.5)
    arrow(ax, (.835, .775), (.835, .737), "", rad=0)
    box(ax, .69, .40, .29, .085, "IonosphericLayer\nE · Es · F1 · F2 · D", "#b07fc7", 9.5)
    arrow(ax, (.835, .545), (.835, .487), "", rad=0, off=(0, 0))
    ax.text(.845, .513, "reflectsFromLayer", ha="left", va="center", fontsize=7.5,
            color="#555", style="italic")

    # формы
    box(ax, .02, .145, .96, .19, "", C_SH)
    ax.text(.5, .313, "Формы SHACL — что именно проверяется", ha="center", va="center",
            fontsize=10.5, color="white", fontweight="bold")
    ax.text(.5, .225, "S1 порядок МНЧ по кратности   ·   S2 монотонность задержки по кратности   ·   S3 парность лучей\n"
                      "S4 порядок задержки по высоте отражения   ·   S5 два следа = одна мода   ·   S6 верхний луч задержаннее нижнего\n"
                      "V3 кратность задержки (ВЗ)   ·   V4 пара O/X через гирочастоту   ·   S7 то же для наклонной трассы\n"
                      "Q1–Q10 согласованность характеристик и букв РД   ·   H0–H5 гигиена графа",
            ha="center", va="center", fontsize=8.8, color="white", linespacing=1.75)
    for x in (.17, .5, .835):
        arrow(ax, (x, .40), (x, .337), "", color="#a83232", rad=0)
    ax.text(.5, .09, "Формы не описывают ионосферу — они отсекают интерпретации, которых в ней быть не может",
            ha="center", fontsize=10, color=C_SH, style="italic")
    fig.savefig(OUT / "onto_classes.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(13.5, 4.5)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .93, "Трёхстадийная проверка: почему нельзя просто «прогнать SHACL»",
            ha="center", fontsize=13, fontweight="bold")
    st = [(.02, "1. Гигиена графа\nH0–H5", "#6b6b6b",
           "канонические литералы\n(numpy.float64 ломает\nарифметику форм),\nпривязка следов и мод,\nзамкнутость перечислений"),
          (.35, "2. Замыкание OWL 2 RL\nowlrl", "#1f4e79",
           "выводятся неявные факты:\nподклассы, обратные и\nтранзитивные свойства.\nБЕЗ этого шага формы\nмолча пропускают нарушения"),
          (.68, "3. Формы SHACL\nS · V · Q", C_SH,
           "проверка в замкнутом мире:\nViolation — физически\nневозможно,\nWarning — подозрительно")]
    for x, title, col, body in st:
        box(ax, x, .60, .30, .16, title, col, 11)
        ax.text(x + .15, .47, body, ha="center", va="top", fontsize=8.6, color="#333", linespacing=1.5)
    for x in (.325, .655):
        arrow(ax, (x, .68), (x + .022, .68), "", rad=0)
    ax.text(.5, .09, "Результат: сцена либо согласована с методикой, либо названо конкретное нарушенное правило",
            ha="center", fontsize=10, color="#1a7a3a", fontweight="bold")
    fig.savefig(OUT / "onto_pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    classes(); pipeline()
    print("готово:", ", ".join(p.name for p in sorted(OUT.glob("onto_*.png"))))
