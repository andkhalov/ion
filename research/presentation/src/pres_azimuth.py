# -*- coding: utf-8 -*-
"""Из одной вертикальной точки — семейство наклонных трасс по азимутам; расщепление O/X зависит
от направления, потому что магнитное поле Земли анизотропно (угол θ между нормалью волны и полем)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyon import digi_formats as dfm, oblique_synth as obs                    # noqa: E402

OUT = ROOT / "research/presentation/fig"
SAO = ROOT / "data/RSF-samples-w-img-n-sao-n-dft/scaled"
STATIONS = [("средние широты (Юлиусру, 54.6° с. ш.)", 68.0, 1.30),
            ("магнитный экватор (Хикамарка)", 2.0, 0.92)]


def profile():
    for f in sorted(SAO.glob("*.SAO")):
        s = dfm.read_sao(f)
        ph = np.asarray(s.get("profile_h", []), float); pf = np.asarray(s.get("profile_fp", []), float)
        if np.isfinite(ph).sum() > 10:
            return ph, pf
    raise SystemExit


def trace():
    for f in sorted(SAO.glob("*.SAO")):
        s = dfm.read_sao(f)
        fv = np.asarray(s.get("F2o_freq", []), float); hv = np.asarray(s.get("F2o_vh", []), float)
        ok = np.isfinite(fv) & np.isfinite(hv) & (hv > 50) & (fv > .5)
        if ok.sum() > 10:
            return fv[ok], hv[ok]
    raise SystemExit


def main(D=1000.0):
    fv, hv = trace()
    az = np.arange(0, 360, 5.0)
    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1.35], wspace=.28, left=.04, right=.985,
                          top=.83, bottom=.12)
    fig.suptitle("Из ОДНОЙ вертикальной ионограммы — семейство наклонных: направление трассы меняет картину",
                 fontsize=13.5, fontweight="bold", y=.955)

    # 1. веер трасс
    ax = fig.add_subplot(gs[0, 0], projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    for a in np.arange(0, 360, 30):
        ax.plot([np.radians(a)] * 2, [0, D], color="#4a7ab5", lw=1.4, alpha=.75)
        ax.plot(np.radians(a), D, "o", ms=4.5, color="#1f4e79")
    ax.plot(0, 0, "*", ms=18, color="#c0392b", zorder=5)
    ax.set_rlim(0, D * 1.12); ax.set_rticks([500, 1000]); ax.set_yticklabels(["500", "1000 км"], fontsize=7)
    ax.tick_params(labelsize=7.5); ax.grid(alpha=.35)
    ax.set_title("1. Одна станция —\nтрассы по всем азимутам", fontsize=10, fontweight="bold", pad=14)

    # 2. O и X на наклонной трассе: разделение по ЧАСТОТЕ задаётся гирочастотой и от азимута НЕ зависит
    ax = fig.add_subplot(gs[0, 1])
    dip, fB = STATIONS[0][1], STATIONS[0][2]
    ph, pf = profile()
    h0 = float(np.median(hv)); phi0 = obs.phi0_at(h0, D, 1)
    th = obs.theta_apex(dip, 0.0, phi0)
    fo, Po = obs.oblique_transform(fv, hv, D, 1, "spherical")
    fx_v, hx_v = obs.x_trace_from_o(fv, hv, fB, prof_h=ph, prof_fp=pf, theta=th)
    fx, Px = obs.oblique_transform(fx_v, hx_v, D, 1, "spherical")
    ax.plot(fo, Po, "-", lw=2.4, color="#1f4e79", label="O — обыкновенная волна")
    ax.plot(fx, Px, "--", lw=2.0, color="#c0392b", label="X — необыкновенная волна")
    k, kx = int(np.argmax(fo)), int(np.argmax(fx))
    ax.plot([fo[k], fx[kx]], [Po[k], Px[kx]], "o", ms=7, color="black", zorder=5)
    ax.annotate("", xy=(fx[kx], Px[kx] * .965), xytext=(fo[k], Px[kx] * .965),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.4))
    ax.text((fo[k] + fx[kx]) / 2, Px[kx] * .94, f"МПЧ_X − МПЧ_O = {fx[kx] - fo[k]:.2f} МГц",
            ha="center", fontsize=9, fontweight="bold")
    ax.text(.03, .97, "fo² = fx·(fx − fB)\nразделение задаёт гирочастота fB;\nот азимута НЕ зависит",
            transform=ax.transAxes, va="top", fontsize=8.5, color="#333",
            bbox=dict(boxstyle="round,pad=.4", fc="#fffbe6", ec="#ddd"))
    ax.set_xlabel("частота, МГц"); ax.set_ylabel("групповой путь P′, км")
    ax.set_title(f"2. Обыкновенная и необыкновенная волны\nD = {D:.0f} км, fB = {fB} МГц", fontsize=10, fontweight="bold")
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right"); ax.margins(y=.12)

    # 3. что на самом деле зависит от азимута: НЕ частота, а высота (задержка) X-следа
    ax = fig.add_subplot(gs[0, 2]); ax2 = ax.twinx()
    ph, pf = profile()
    h0 = float(np.median(hv)); phi0 = obs.phi0_at(h0, D, 1)
    for (name, dip, fB), col in zip(STATIONS, ("#1f4e79", "#c0392b")):
        dh, ths = [], []
        for a in az:
            th = obs.theta_apex(dip, a, phi0); ths.append(np.degrees(th))
            ho = obs.hprime_from_profile(ph, pf, fv, fB, "O", th)
            fx = fB / 2 + np.sqrt((fB / 2) ** 2 + fv ** 2)
            hx = obs.hprime_from_profile(ph, pf, fx, fB, "X", th)
            m = np.isfinite(ho) & np.isfinite(hx)
            dh.append(float(np.median(hx[m] - ho[m])) if m.sum() else np.nan)
        ax.plot(az, dh, "-", lw=2.2, color=col, label=name.split("(")[0].strip())
        ax2.plot(az, ths, ":", lw=1.4, color=col, alpha=.6)
    ax.set_xlabel("азимут трассы, ° от севера"); ax.set_ylabel("сдвиг X-следа по высоте h′x − h′o, км")
    ax2.set_ylabel("угол θ между нормалью волны и полем, °", fontsize=8.5, color="#666")
    ax2.tick_params(labelsize=7.5, colors="#666")
    ax.set_xticks(np.arange(0, 361, 90)); ax.grid(alpha=.3)
    ax.set_title("3. От азимута зависит ВЫСОТА X-следа, а не частота\n(сплошная — сдвиг, пунктир — угол θ)",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="best")

    fig.savefig(OUT / "azimuth_ox.png", dpi=145, bbox_inches="tight"); plt.close(fig)
    print("готово: azimuth_ox.png")


if __name__ == "__main__":
    main()
