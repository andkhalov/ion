# -*- coding: utf-8 -*-
"""Карта проверки без ручной разметки и архитектура состязательной модели шума."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

ROOT = Path(__file__).resolve().parent.parent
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
    fig, ax = plt.subplots(figsize=(9.5, 8.4))
    ax.set_facecolor("#eaf2f8")
    for la in range(50, 76, 5):
        ax.axhline(la, color="#c8d8e4", lw=.7, zorder=0)
        ax.text(3.2, la + .25, f"{la}° с.ш.", fontsize=7, color="#8aa")
    for lo in range(0, 41, 10):
        ax.axvline(lo, color="#c8d8e4", lw=.7, zorder=0)
        ax.text(lo + .2, 51.2, f"{lo}°", fontsize=7, color="#8aa")
    sgo, tro, jr = (PTS[0][1], PTS[0][2]), (PTS[1][1], PTS[1][2]), (PTS[2][1], PTS[2][2])
    for a, b, col, lab, ok in ((sgo, tro, "#1a7a3a", "рабочая трасса", True),
                               (jr, tro, "#999", "нет распространения", False)):
        la, lo = gc(a, b)
        ax.plot(lo, la, "-" if ok else "--", lw=3 if ok else 2, color=col, zorder=3, alpha=.95)
        m = len(la) // 2
        ax.text(lo[m] + (0 if ok else -1.2), la[m] + (1.9 if ok else -1.6), f"{dist(a, b):.0f} км\n{lab}", ha="center",
                fontsize=9, color=col, fontweight="bold" if ok else "normal",
                bbox=dict(boxstyle="round,pad=.28", fc="white", ec=col, alpha=.92))
    for name, la, lo, role in PTS:
        col = {"rx": "#c0392b", "tx": "#1f4e79", "tx2": "#777"}[role]
        ax.plot(lo, la, "o", ms=15 if role == "rx" else 11, color=col, zorder=5,
                mec="white", mew=1.8)
        ax.text(lo + (2.6 if role == "tx" else 0), la + (1.25 if role != "tx2" else -2.1), name, ha="center",
                va="bottom" if role != "tx2" else "top", fontsize=10, fontweight="bold", color=col, zorder=6)
    ax.add_patch(Circle((tro[1], tro[0]), 1.15, fc="none", ec="#c0392b", lw=1.6, ls=":", zorder=4))
    ax.annotate("здесь ДВА независимых прибора:\nчирп-приёмник (наклонное)\n+ ионозонд DPS-4 TR169 (вертикальное)",
                xy=(tro[1], tro[0]), xytext=(tro[1] + 7.5, tro[0] + 2.2), fontsize=9, color="#c0392b",
                ha="left", arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.4),
                bbox=dict(boxstyle="round,pad=.4", fc="#fff5f5", ec="#c0392b"))
    ax.set_xlim(2, 42); ax.set_ylim(50, 76); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Проверка без ручной разметки: два прибора в одном пункте",
                 fontsize=13, fontweight="bold", pad=12)
    fig.text(.5, .035,
             "Наклонный снимок приходит с чирп-приёмника в Тромсё. Вертикальный зонд в том же пункте независимо меряет\n"
             "foF2, hmF2 и толщину слоя. Пересчитав их секансом на 430 км, получаем, какой ДОЛЖНА быть МПЧ.\n"
             "Сравнение с тем, что прочитала модель, и есть проверка — ручная разметка не нужна.",
             ha="center", fontsize=9.5, linespacing=1.7,
             bbox=dict(boxstyle="round,pad=.5", fc="#f4f4f0", ec="#bbb"))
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
