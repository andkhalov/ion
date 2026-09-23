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
    ax.set_title(title, fontsize=18, fontweight="bold", color=color, pad=10)
    ax.tick_params(labelsize=13)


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
    from matplotlib.patches import Patch
    r = pick[0]
    xi = X[r["i"], 0].numpy() if torch.is_tensor(X) else X[r["i"], 0]
    xl = span(pm[r["i"]], X[r["i"]].numpy() if torch.is_tensor(X) else X[r["i"]])
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, (mask, ttl) in zip(axes, ((None, "сырьё"), (pm[r["i"]], "разметка модели"),
                                      (r["fixed"], "после ремонта по онтологии"))):
        panel(ax, xi, mask, ttl, xl)
        ax.set_xlabel("частота, МГц", fontsize=15)
    axes[0].set_ylabel("действующая высота, км", fontsize=15)
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in
                        (("cyan", "F2"), ("lime", "F1"), ("yellow", "E"), ("magenta", "Es"))],
               loc="upper center", ncol=4, fontsize=16, frameon=False, bbox_to_anchor=(.5, .995))
    fig.tight_layout(rect=(0, .01, 1, .90))
    fig.savefig(OUT / "onto_cases.png", dpi=145, bbox_inches="tight"); plt.close(fig)
    print("готово: onto_cases.png")
    for r in pick:
        print(f"  {r['station']} {r['time']}: {r['codes']} → {r['act']}; h′F {r['hF_b']:.0f}→{r['hF_a']:.0f} (ARTIST {r['hF_art']:.0f})")


if __name__ == "__main__":
    main()
