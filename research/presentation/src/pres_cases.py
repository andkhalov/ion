# -*- coding: utf-8 -*-
"""Реальные случаи срабатывания онтологии: предсказание модели нарушает форму, ремонт её снимает."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyon import canon, gates, repair as rp, scaler, training as T, validate as vd   # noqa: E402
from pyon.training import masked_profile, hm_of                                     # noqa: E402
from pyon.external_test import load_net                                              # noqa: E402

OUT = ROOT / "research/presentation/fig"
CMAP = ListedColormap(["black", "cyan", "lime", "yellow", "magenta"])
DEV = torch.device("cuda")


def panel(ax, x, pm, title, sub=""):
    ax.imshow(x, origin="lower", aspect="auto", cmap="inferno", interpolation="nearest",
              extent=[canon.F_MIN, canon.F_MAX, canon.H_MIN, canon.H_MAX])
    if pm is not None:
        m = np.ma.masked_where(pm == 0, pm)
        ax.imshow(m, origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=4, alpha=.95,
                  interpolation="nearest", extent=[canon.F_MIN, canon.F_MAX, canon.H_MIN, canon.H_MAX])
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    if sub:
        ax.set_xlabel(sub, fontsize=8)
    ax.tick_params(labelsize=7)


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
    fig, axes = plt.subplots(len(pick), 3, figsize=(13.5, 3.5 * len(pick)), constrained_layout=True)
    fig.suptitle("Онтология на инференсе: что именно она ловит и что делает", fontsize=13.5, fontweight="bold")
    for k, r in enumerate(pick):
        panel(axes[k, 0], X[r["i"], 0].numpy() if torch.is_tensor(X) else X[r["i"], 0], None,
              f"{r['station']} {r['time']}\nсырьё", "частота, МГц")
        panel(axes[k, 1], X[r["i"], 0].numpy() if torch.is_tensor(X) else X[r["i"], 0], pm[r["i"]],
              f"предсказание → НАРУШЕНИЕ {', '.join(r['codes'])}", "частота, МГц")
        panel(axes[k, 2], X[r["i"], 0].numpy() if torch.is_tensor(X) else X[r["i"], 0], r["fixed"],
              f"после ремонта: {r['act'][0]} {r['act'][1]}" if r["act"] else "починить не удалось", "частота, МГц")
        axes[k, 0].set_ylabel("действующая высота, км", fontsize=8)
        msg = re.sub(r"http\S*?#\S*?_m(\d+)", lambda g: {"1": "F2", "2": "F1", "3": "E", "4": "Es"}.get(g.group(1), "моды"), r["msg"])
        msg = msg.replace(" -- ", ": ").replace("нарушена упорядоченность задержки по высоте отражения",
                                                "S4 — порядок задержки по высоте отражения")
        txt = (f"{msg}\n"
               f"h′F: было {r['hF_b']:.0f} → стало {r['hF_a']:.0f} км   (ARTIST {r['hF_art']:.0f})      "
               f"foF2: {r['fo_b']:.2f} → {r['fo_a']:.2f} МГц   (ARTIST {r['fo_art']:.2f}) — не изменилась")
        axes[k, 1].text(.5, -.30, txt, transform=axes[k, 1].transAxes, ha="center", va="top",
                        fontsize=7.6, color="#a83232", linespacing=1.6)
    fig.savefig(OUT / "onto_cases.png", dpi=145, bbox_inches="tight"); plt.close(fig)
    print("готово: onto_cases.png")
    for r in pick:
        print(f"  {r['station']} {r['time']}: {r['codes']} → {r['act']}; h′F {r['hF_b']:.0f}→{r['hF_a']:.0f} (ARTIST {r['hF_art']:.0f})")


if __name__ == "__main__":
    main()
