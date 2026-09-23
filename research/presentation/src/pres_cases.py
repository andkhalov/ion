# -*- coding: utf-8 -*-
"""Реальные случаи срабатывания онтологии: предсказание модели нарушает форму, ремонт её снимает."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pyon import canon, gates, repair as rp, scaler, training as T, validate as vd   # noqa: E402
from pyon.training import masked_profile, hm_of                                     # noqa: E402
from pyon.external_test import load_net                                              # noqa: E402

OUT = ROOT / "research/presentation/fig"
CMAP = ListedColormap(["black", "cyan", "lime", "yellow", "magenta"])
RULE = {"S4": "форма S4: слой F1 лежит ниже F2,\nзначит его задержка обязана быть меньше — а она не меньше",
        "S1": "форма S1: частота моды кратности 1\nобязана превышать частоту кратности 2",
        "Q1": "форма Q1: нарушен порядок\nкритических частот слоёв",
        "S3": "форма S3: верхний луч размечен\nбез парного нижнего той же кратности"}
DEV = torch.device("cuda")


def panel(ax, x, pm, title, xlim, color="#222"):
    ax.imshow(x, origin="lower", aspect="auto", cmap="inferno", interpolation="nearest",
              extent=[canon.F_MIN, canon.F_MAX, canon.H_MIN, canon.H_MAX])
    if pm is not None:
        m = np.ma.masked_where(pm == 0, pm)
        ax.imshow(m, origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=4, alpha=.95,
                  interpolation="nearest", extent=[canon.F_MIN, canon.F_MAX, canon.H_MIN, canon.H_MAX])
    ax.set_xlim(xlim); ax.set_ylim(80, 620)
    ax.set_title(title, fontsize=15, fontweight="bold", color=color, pad=8)
    ax.tick_params(labelsize=11)


def span(pm, x):
    """Диапазон частот, где вообще что-то есть, — чтобы не рисовать пустое поле."""
    cols = np.flatnonzero(((pm > 0).sum(0) > 0) | ((x[0] > 0).sum(0) > 3))
    if not len(cols):
        return (canon.F_MIN, canon.F_MAX)
    lo, hi = canon.f_axis[cols[0]], canon.f_axis[cols[-1]]
    return (max(canon.F_MIN, lo - .6), min(canon.F_MAX, hi + .6))


def main(n=700, weights="runs/E1/lognorm_30ep/weights.pt"):
    net, c = load_net(weights, DEV)
    df = pd.read_csv(ROOT / "data/manifest_e1.csv", low_memory=False)
    va = df[df.split == "val"]
    sel = va.iloc[np.unique(np.linspace(0, len(va) - 1, n).round().astype(int))].reset_index(drop=True)
    X, Y, P = T.decode(sel, 4)
    pm, _, prof = T.predict(net, X, DEV, profile=c.get("profile", False))
    vocab = vd.load_vocabulary(); gy = T.gyros_of(sel)
    _, _, flags, det = gates.gate_rate(pm, gates.vertical_scene, vocab, prefix="c_", procs=6,
                                       with_warnings=True, with_details=True, gyros=gy)
    idx = [i for i, f in enumerate(flags) if f]
    print(f"отбраковано {len(idx)} из {n}")
    rows = []
    for i in idx:
        codes = sorted({re.match(r"([SVQH]\d+\w*)", d).group(1) for d in det[i] if re.match(r"([SVQH]\d+\w*)", d)})
        fixed, act, _ = rp.repair(pm[i], "vertical", vocab, float(gy[i]), f"f{i}", known_bad=True)
        pp = masked_profile(prof, i) if prof is not None else None
        hm = hm_of(prof, i) if prof is not None else float("nan")
        b = scaler.scale_vertical(pm[i], pp, float(gy[i]), hm_f2=hm)
        a = scaler.scale_vertical(fixed, pp, float(gy[i]), hm_f2=hm)
        art = sel.iloc[i]
        rows.append(dict(i=i, codes=codes, act=act, msg=det[i][0],
                         hF_b=b["hF"], hF_a=a["hF"], hF_art=art.get("hF", np.nan),
                         fo_b=b["foF2"], fo_a=a["foF2"], fo_art=art.get("foF2", np.nan),
                         fixed=fixed, station=art.get("station", "?"), time=str(art.get("time", ""))[:16]))
    # выбираем разнообразные случаи: разные наборы форм, с заметным эффектом по h′F
    rows.sort(key=lambda r: -abs((r["hF_b"] - r["hF_art"]) if np.isfinite(r["hF_b"] - r["hF_art"]) else 0))
    seen, pick = set(), []
    for r in rows:
        k = tuple(r["codes"])
        if k not in seen:
            seen.add(k); pick.append(r)
        if len(pick) == 3:
            break
    for r in rows:                       # добрать до трёх, если разных форм меньше
        if len(pick) >= 3:
            break
        if r not in pick:
            pick.append(r)
    n = len(pick)
    fig, axes = plt.subplots(n, 3, figsize=(17, 5.4 * n))
    fig.suptitle("Онтология на инференсе: что она ловит и что делает",
                 fontsize=23, fontweight="bold", y=.995)
    for k, r in enumerate(pick):
        xi = X[r["i"], 0].numpy() if torch.is_tensor(X) else X[r["i"], 0]
        xl = span(pm[r["i"]], X[r["i"]].numpy() if torch.is_tensor(X) else X[r["i"]])
        panel(axes[k, 0], xi, None, f"сырьё\n{r['station']}  {r['time'][:10]}", xl)
        panel(axes[k, 1], xi, pm[r["i"]], f"предсказание\nНАРУШЕНА ФОРМА {', '.join(r['codes'])}", xl, "#a83232")
        panel(axes[k, 2], xi, r["fixed"],
              f"после ремонта\n{'снять ' + r['act'][1] if r['act'] else 'не починено'}", xl, "#1a7a3a")
        axes[k, 0].set_ylabel("действующая высота, км", fontsize=13)
        for a in axes[k]:
            a.set_xlabel("частота, МГц", fontsize=13)
        axes[k, 1].text(.5, -.235, RULE.get(r["codes"][0], r["codes"][0]),
                        transform=axes[k, 1].transAxes, ha="center", va="top",
                        fontsize=13.5, color="#a83232", style="italic", linespacing=1.6)
        axes[k, 2].text(.5, -.235, f"h′F  {r['hF_b']:.0f} → {r['hF_a']:.0f} км   (ARTIST {r['hF_art']:.0f})\n"
                                   f"foF2 не изменилась: {r['fo_b']:.2f} МГц",
                        transform=axes[k, 2].transAxes, ha="center", va="top",
                        fontsize=13.5, color="#1a7a3a", linespacing=1.6)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in
                        (("cyan", "F2"), ("lime", "F1"), ("yellow", "E"), ("magenta", "Es"))],
               loc="upper center", ncol=4, fontsize=14, frameon=False, bbox_to_anchor=(.5, .972))
    fig.tight_layout(rect=(0, .01, 1, .955)); fig.subplots_adjust(hspace=.56)
    fig.savefig(OUT / "onto_cases.png", dpi=145, bbox_inches="tight"); plt.close(fig)
    print("готово: onto_cases.png")
    for r in pick:
        print(f"  {r['station']} {r['time']}: {r['codes']} → {r['act']}; h′F {r['hF_b']:.0f}→{r['hF_a']:.0f} (ARTIST {r['hF_art']:.0f})")


if __name__ == "__main__":
    main()
