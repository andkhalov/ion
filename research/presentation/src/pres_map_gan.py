# -*- coding: utf-8 -*-
"""Карта проверки без ручной разметки и архитектура состязательной модели шума."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/presentation/fig"

# (имя, широта, долгота, роль)
PTS = [("Соданкюля\nSGO", 67.37, 26.63, "tx"), ("Тромсё\nTR169 + приёмник", 69.58, 19.23, "rx"),
       ("Юлиусру\nJR055", 54.63, 13.37, "tx2")]


def gc(p1, p2, n=80):
    """Дуга большого круга между точками (широта, долгота) в градусах."""
    la1, lo1, la2, lo2 = map(np.radians, (p1[0], p1[1], p2[0], p2[1]))
    d = 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 +
                              np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
    f = np.linspace(0, 1, n)
    a, b = np.sin((1 - f) * d) / np.sin(d), np.sin(f * d) / np.sin(d)
    x = a * np.cos(la1) * np.cos(lo1) + b * np.cos(la2) * np.cos(lo2)
    y = a * np.cos(la1) * np.sin(lo1) + b * np.cos(la2) * np.sin(lo2)
    z = a * np.sin(la1) + b * np.sin(la2)
    return np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x))


def dist(p1, p2):
    la1, lo1, la2, lo2 = map(np.radians, (p1[0], p1[1], p2[0], p2[1]))
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 +
                                          np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))


def themap():
    """Схема проверки: две независимые цепочки из одного пункта сходятся в сравнении."""
    fig, ax = plt.subplots(figsize=(18, 9.5)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .965, "Проверка без ручной разметки", ha="center", fontsize=24, fontweight="bold")
    ax.text(.5, .918, "в Тромсё стоят ДВА независимых прибора — этого достаточно",
            ha="center", fontsize=15, color="#666")

    # ---- геометрия трассы
    xs = np.linspace(.09, .91, 300)
    ax.plot(xs, .655 + .016 * np.cos((xs - .5) * 3.4), color="#8B6F47", lw=3, zorder=2)
    ax.fill_between(xs, .655 + .016 * np.cos((xs - .5) * 3.4), .60, color="#e6dcc8", zorder=1)
    ax.plot(xs, .845 + .022 * np.cos((xs - .5) * 3.4), color="#4a90d9", lw=2, ls="--", zorder=2)
    ax.text(.115, .862, "ионосфера", ha="left", fontsize=14, color="#4a90d9", fontweight="bold")
    tx, rx, ap = (.17, .672), (.83, .672), (.50, .845)
    for p_, lab, col in ((tx, "Соданкюля\nпередатчик", "#1f4e79"), (rx, "ТРОМСЁ", "#c0392b")):
        ax.plot(*p_, "^", ms=22, color=col, zorder=5)
        ax.text(p_[0], p_[1] - .055, lab, ha="center", va="top", fontsize=15,
                fontweight="bold", color=col)
    for a, b in ((tx, ap), (ap, rx)):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#c0392b", lw=2.6))
    ax.plot(*ap, "o", ms=11, color="#c0392b", zorder=5)
    ax.annotate("", xy=(.83, .838), xytext=rx, arrowprops=dict(arrowstyle="<->", color="#1a7a3a", lw=2.6))
    ax.text(.5, .705, "наклонная трасса, 389 км", ha="center", fontsize=13.5, color="#c0392b")
    ax.text(.862, .755, "вертикальное\nзондирование", ha="left", fontsize=13.5, color="#1a7a3a")

    # ---- две цепочки
    L, R, w, h = .045, .545, .41, .095
    ax.add_patch(FancyBboxPatch((L, .38), w, h, boxstyle="round,pad=.014", fc="#c0392b", ec="none"))
    ax.text(L + w / 2, .427, "чирп-приёмник → PNG 1200×900", ha="center", va="center",
            fontsize=15, color="white", fontweight="bold")
    ax.add_patch(FancyBboxPatch((R, .38), w, h, boxstyle="round,pad=.014", fc="#1a7a3a", ec="none"))
    ax.text(R + w / 2, .427, "ионозонд DPS-4 → ARTIST", ha="center", va="center",
            fontsize=15, color="white", fontweight="bold")
    ax.annotate("", xy=(L + w / 2, .485), xytext=(.79, .655),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=2.2))
    ax.annotate("", xy=(R + w / 2, .485), xytext=(.855, .655),
                arrowprops=dict(arrowstyle="->", color="#1a7a3a", lw=2.2))

    for x0, txt, col in ((L, "НАША МОДЕЛЬ\nчитает картинку", "#c0392b"),
                         (R, "foF2, hmF2, толщина слоя\n→ НАШ СЕКАНС на 389 км", "#1a7a3a")):
        ax.add_patch(FancyBboxPatch((x0, .225), w, .115, boxstyle="round,pad=.014",
                                    fc="white", ec=col, lw=2.4))
        ax.text(x0 + w / 2, .283, txt, ha="center", va="center", fontsize=15,
                color=col, fontweight="bold", linespacing=1.5)
        ax.annotate("", xy=(x0 + w / 2, .345), xytext=(x0 + w / 2, .375),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
        ax.annotate("", xy=(x0 + w / 2, .155), xytext=(x0 + w / 2, .222),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
        ax.text(x0 + w / 2 + .10, .188, "МПЧ, которую видит" if col == "#c0392b" else "МПЧ, которая ДОЛЖНА быть",
                ha="left", va="center", fontsize=14, color=col)

    ax.add_patch(FancyBboxPatch((.24, .035), .52, .105, boxstyle="round,pad=.014", fc="#1f4e79", ec="none"))
    ax.text(.5, .088, "С Р А В Н Е Н И Е", ha="center", va="center", fontsize=18,
            color="white", fontweight="bold")
    ax.text(.5, .055, "модель не знает ни времени, ни станции, ни показаний зонда",
            ha="center", va="center", fontsize=13, color="white", alpha=.9)
    fig.savefig(OUT / "map_validation.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def box(ax, x, y, w, h, t, fc, fs=9, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec="none", zorder=2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold", zorder=3, linespacing=1.4)


def arr(ax, p1, p2, lab="", col="#555", fs=8):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=col, zorder=1))
    if lab:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + .022, lab, ha="center", fontsize=fs, color=col)


def gan():
    fig, ax = plt.subplots(figsize=(14.5, 6.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(.5, .975, "Модель шума: из разметки — правдоподобная ионограмма",
            ha="center", fontsize=13.5, fontweight="bold")
    ax.text(.5, .935, "обратная задача к распознаванию; она и создаёт обучающие данные, которых не существует",
            ha="center", fontsize=9.5, color="#555")

    box(ax, .02, .72, .17, .13, "Разметка\nмаска слоёв\n128×128", "#1f4e79", 9)
    box(ax, .02, .56, .17, .095, "Латентный код z\n+ попиксельный шум", "#4a7ab5", 8.5)
    box(ax, .245, .60, .21, .25, "ГЕНЕРАТОР\n\nU-Net\n+ FiLM-модуляция по z\nв каждом блоке декодера\n"
                                 "+ инъекция шума\nпопиксельно", "#1a7a3a", 9)
    arr(ax, (.19, .785), (.243, .74)); arr(ax, (.19, .607), (.243, .68))
    box(ax, .51, .70, .20, .105, "Выход:\nсквозной вентиль ×\nсигмоидная амплитуда", "#3a9b5c", 8.5)
    arr(ax, (.455, .725), (.508, .752))
    ax.text(.61, .638, "без сквозного вентиля выход\nсхлопывался в нули", ha="center", fontsize=7.6,
            color="#a83232", style="italic")
    box(ax, .51, .49, .20, .085, "Синтетическая\nионограмма", "#3a9b5c", 9.5)
    arr(ax, (.61, .70), (.61, .578))
    box(ax, .51, .345, .20, .085, "РЕАЛЬНАЯ\nионограмма", "#1f4e79", 9.5)

    box(ax, .775, .45, .20, .19, "ДИСКРИМИНАТОР\n\nPatchGAN\n+ спектральная\nнормировка", "#a83232", 9)
    arr(ax, (.712, .532), (.773, .565), "", "#3a9b5c"); arr(ax, (.712, .388), (.773, .50), "", "#1f4e79")
    ax.text(.875, .405, "реальная или сгенерированная?", ha="center", fontsize=8.5, color="#a83232",
            fontweight="bold")
    ax.plot([.875, .875, .35], [.44, .325, .325], color="#a83232", lw=1.4, zorder=1)
    ax.add_patch(FancyArrowPatch((.35, .325), (.35, .598), arrowstyle="-|>", mutation_scale=13,
                                 lw=1.4, color="#a83232", zorder=1))
    ax.text(.615, .305, "градиент состязательной ошибки → генератор", fontsize=8.5, color="#a83232",
            ha="center", va="top", style="italic")

    ax.add_patch(FancyBboxPatch((.02, .04), .95, .165, boxstyle="round,pad=0.012", fc="#f4f4f0", ec="#bbb"))
    ax.text(.495, .175, "Функция потерь и что она даёт", ha="center", fontsize=10, fontweight="bold")
    ax.text(.495, .105, "hinge (состязательная)  +  2 × сопоставление признаков  +  5 × L1 по расширенной области следа  +  EMA весов\n\n"
                        "Регрессия на этой задаче обязана выдавать условное среднее — размытые пятна: маска не говорит, ГДЕ пройдут помехи.\n"
                        "Состязательная модель рисует и кратники, и полосы помех, которых в маске нет, — она выучила, что на ионограмме бывает.",
            ha="center", va="center", fontsize=8.8, linespacing=1.7)
    fig.savefig(OUT / "gan_arch.png", dpi=145, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    themap(); gan(); print("готово: map_validation.png, gan_arch.png")
