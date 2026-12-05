# -*- coding: utf-8 -*-
"""
finetune.py — этап E7: дообучение сети статьи на картинках ионограмм и «Парусе-А» (research/09-finetune.md).

Сеть и функция потерь — как в pyon.training (U-Net d4 b32 + голова профиля; CE с весами классов статьи,
профиль, L_logic с правилами детача pyon.logic); старт — с весов статьи. Новое: смесь источников
(GIRO, Ion2Png, DIAS, «Парус», ИПГ, повтор RSF) с весами на эпоху; проверка и журнал — по источникам.

Источники и разбиение — pyon.corpus7 (data/e7/manifest_<источник>.csv), RSF — data/manifest_e1.csv;
проверка RSF — те же 4000 ионограмм, что в статье (local/runs_archive/round1/E1/lognorm/val_readouts.csv).

Журнал TensorBoard: runs/E7/<прогон> — `1_train/*` потери; `2_val/<источник>/*` меры; `2_val/mean/foF2_med` —
критерий выбора эпохи; изображения `ionograms/<источник>` (вход | метка | разметка сети) на фиксированном
наборе runs/E7/logging_set.json; `track/<источник>_<сутки>` — суточный ход foF2 (метка точками, сеть линией).

Запуск (из корня проекта):
  python -m pyon.finetune train --run u_lognorm [--variant lognorm|baseline] [--dry] [--smoke]
  python -m pyon.finetune test --run u_lognorm      # тестовые части + контур онтологии → runs/E7/<прогон>/test.json
  python -m pyon.finetune tracks --runs u_lognorm,u_base   # суточный ход на сутках журнала → runs/E7/tracks.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyon import canon, logic, scaler, tblog                                    # noqa: E402
from pyon import loader as L                                                    # noqa: E402
from pyon import training as T                                                  # noqa: E402
from pyon.models import UNet, n_params                                          # noqa: E402

E7 = ROOT / "data/e7"
SOURCES = ("giro", "ion2png", "dias", "parus", "ipg", "rsf")
RSF_VAL = ROOT / "local/runs_archive/round1/E1/lognorm/val_readouts.csv"
TEST_SPLITS = {"giro": ["test", "test_station"], "ion2png": ["test"], "dias": ["test"],
               "parus": ["test", "test_regime"], "ipg": ["test", "test_regime"]}


@dataclass
class FTConfig:
    run: str = "u_lognorm"
    stage: str = "E7"
    init: str = "local/runs_archive/round1/E1/lognorm/weights.pt"
    variant: str = "lognorm"                 # lognorm | baseline (без L_logic)
    lam: float = 0.5
    lam_prof: float = 0.5
    epochs: int = 16
    samples_per_epoch: int = 200_000
    batch: int = 64
    lr: float = 5e-4
    amp: bool = True
    workers: int = 12                        # загрузка упирается в диск (HDD), не в CPU: 7 → 145 обр/с, 12 → 187 (холодный замер)
    seed: int = 0
    mix: str = "giro:0.35,ion2png:0.10,dias:0.10,parus:0.15,ipg:0.10,rsf:0.20"
    val_per_source: int = 1000
    images_every: int = 2
    echo_lo: int = 30
    echo_hi: int = 80
    jitter_db: float = 6.0
    block: int = 2048                        # длина блока подряд идущих образцов (BlockMixSampler)
    piece: int = 8                           # кусок подряд идущих образцов в пакете (пакет = batch/piece кусков разных блоков)
    limit: int = 0                           # smoke: строк на источник (обучение)
    max_steps: int = 0
    dry: bool = False
    device: str = "cuda"


def _mix(s: str) -> dict:
    return {k: float(v) for k, v in (kv.split(":") for kv in s.split(","))}


def manifests() -> dict[str, pd.DataFrame]:
    out = {}
    for src in SOURCES[:-1]:
        f = E7 / f"manifest_{src}.csv"
        if f.exists():
            out[src] = pd.read_csv(f, low_memory=False)
    rsf = pd.read_csv(ROOT / "data/manifest_e1.csv", low_memory=False)
    out["rsf"] = rsf
    return out


def dataset(src: str, df: pd.DataFrame, train: bool, cfg: FTConfig):
    if src in ("giro", "ion2png", "dias"):
        return L.PictureDataset(df, train=train, echo=(cfg.echo_lo, cfg.echo_hi))
    if src in ("parus", "ipg"):
        if src == "ipg" and "traces" not in df:
            df = df.merge(pd.read_csv(E7 / "manifest_parus.csv", usecols=["zip", "id", "traces"], low_memory=False),
                          on=["zip", "id"], how="left")
        return L.ParusDataset(df, picture=(src == "ipg"), train=train, jitter_db=cfg.jitter_db)
    return L.RsfRefDataset(df)


def decode(ds, workers: int, batch: int = 128):
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    xs, ys, ps, rs = zip(*[b for b in dl]) if len(ds) else ([], [], [], [])
    if not xs:
        return None
    return torch.cat(xs), torch.cat(ys), torch.cat(ps), torch.cat(rs)


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed).sort_values(["station", "time"]).reset_index(drop=True)


def evaluate(net, data, meta: pd.DataFrame, dev) -> tuple[dict, np.ndarray, np.ndarray]:
    """Меры источника: сегментация, характеристики против эталона r (как в статье и бенчмарке сервиса)."""
    X, Y, P, R = data
    pm, comps, prof = T.predict(net, X, dev, profile=True)
    gy = pd.to_numeric(meta.get("gyro", pd.Series(np.nan, index=meta.index)), errors="coerce").fillna(1.3).to_numpy()
    rows = [scaler.scale_vertical(pm[k], T.masked_profile(prof, k), f_b=float(gy[k]), hm_f2=T.hm_of(prof, k))
            for k in range(len(pm))]
    pred = {c: np.array([r.get(c, np.nan) for r in rows], float) for c in L.REF_CHARS}
    ref = {c: R[:, j].numpy().astype(float) for j, c in enumerate(L.REF_CHARS)}
    m = {}
    st = T.err_stats(pred["foF2"], ref["foF2"], ref["foF2"])
    d = np.abs(pred["foF2"] - ref["foF2"])
    ok = np.isfinite(d)
    m["foF2_med"] = st.get("med", np.nan)
    m["foF2_rd"] = st.get("rd_exact", np.nan)
    m["foF2_gross"] = float(np.mean(d[ok] > np.maximum(0.5, 0.05 * ref["foF2"][ok]))) if ok.any() else np.nan
    m["foF2_n"] = int(ok.sum())
    m["foF2_missing"] = int((np.isfinite(ref["foF2"]) & ~np.isfinite(pred["foF2"])).sum())
    for c in ("hF", "foE", "foF1", "hmF2"):
        m[f"{c}_med"] = T.err_stats(pred[c], ref[c]).get("med", np.nan)
    m.update({k: v for k, v in T.segmentation_metrics(pm, Y.numpy()).items() if k.startswith("IoU")})
    m["logic_total"] = float(np.mean(sum(comps.values()))) if comps else np.nan
    return m, pm, pred["foF2"]


def row_key(src: str, r) -> str:
    """Устойчивый ключ строки (не индекс: манифест может пересобираться)."""
    if src in ("giro", "ion2png", "dias", "ipg"):
        return str(r["img"])
    if src == "parus":
        return f"{r['zip']}:{r['id']}"
    return str(r["path"])


def rows_by_keys(src: str, df: pd.DataFrame, keys: list) -> pd.DataFrame:
    k = df.apply(lambda r: row_key(src, r), axis=1)
    return df[k.isin(set(keys))].sort_values(["station", "time"]).reset_index(drop=True)


def select_logging_set(mf: dict, path: Path, seed: int = 0) -> dict:
    """Фиксированный набор (выбирается один раз, до обучения): по источнику 2 × {день, ночь} × {спокойно,
    возмущённо} из тестовых частей; суточный ход — по двое суток (спокойные и возмущённые) на источник."""
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(seed)
    out = {"images": {}, "days": {}}
    for src, df in mf.items():
        te = df[df.split.isin(TEST_SPLITS.get(src, ["val"]))] if src != "rsf" else df[df.split == "val"]
        if not len(te):
            continue
        dist = te.get("disturbed", pd.Series(0, index=te.index)).fillna(0).astype(int)
        dn = te.get("daynight", pd.Series("unknown", index=te.index)).fillna("unknown")
        pick = []
        for d_ in ("day", "night"):
            for q in (0, 1):
                cand = te[(dn == d_) & (dist == q)]
                if len(cand):
                    pick += list(cand.index[rng.choice(len(cand), min(2, len(cand)), replace=False)])
        out["images"][src] = [row_key(src, te.loc[i]) for i in pick]
        date = pd.to_datetime(te.time).dt.strftime("%Y-%m-%d")
        days = []
        for q in (0, 1):
            cnt = date[dist == q].value_counts()
            if len(cnt):
                days.append({"date": cnt.index[0], "disturbed": q, "station": str(te.loc[date == cnt.index[0], "station"].iloc[0])})
        out["days"][src] = days
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def train(cfg: FTConfig) -> dict:
    if cfg.dry:
        cfg.limit, cfg.epochs, cfg.max_steps, cfg.val_per_source, cfg.samples_per_epoch = 64, 1, 2, 16, 256
        cfg.stage, cfg.workers = "dry", min(cfg.workers, 2)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    rundir = ROOT / "runs" / cfg.stage / cfg.run
    mix, mf = _mix(cfg.mix), manifests()
    log = tblog.TBLog(rundir, asdict(cfg) | {"torch": torch.__version__, "git": T._git_commit()})
    log.readme(f"## {cfg.stage}/{cfg.run} — дообучение на картинках и «Парусе-А» (research/09-finetune.md)\n"
               f"Старт: `{cfg.init}`; вариант `{cfg.variant}`; смесь `{cfg.mix}`; {cfg.samples_per_epoch} обр./эпоху.\n"
               "**2_val/<источник>/*** — меры против эталона того же сеанса (ARTIST или «Парус»); **2_val/mean/foF2_med** — "
               "критерий выбора эпохи. **ionograms/<источник>** — вход | метка | разметка сети; **track/** — суточный ход foF2.")
    t_all = time.time()
    # --- обучение: смесь источников
    parts, weights, counts = [], [], {}
    for src in SOURCES:
        if src not in mf or mix.get(src, 0) <= 0:
            continue
        tr = mf[src][mf[src].split == "train"]
        if cfg.limit:
            tr = _sample(tr, cfg.limit, cfg.seed)
        if not len(tr):
            continue
        parts.append(dataset(src, tr.reset_index(drop=True), True, cfg))
        weights.append(np.full(len(tr), mix[src] / len(tr)))
        counts[src] = len(tr)
    ds_train = ConcatDataset(parts)
    # блоки подряд идущих образцов (HDD: случайное чтение мелких файлов ≈ 100 мс/файл под нагрузкой)
    sampler = L.BlockMixSampler([len(p_) for p_ in parts], [mix[s_] for s_ in counts], cfg.samples_per_epoch,
                                block=cfg.block, seed=cfg.seed, piece=cfg.piece)
    dl = DataLoader(ds_train, batch_size=cfg.batch, sampler=sampler, num_workers=cfg.workers,
                    persistent_workers=cfg.workers > 0, prefetch_factor=4 if cfg.workers else None,
                    pin_memory=dev.type == "cuda", drop_last=True)
    print(f"[{cfg.stage}/{cfg.run}] обучение: {counts}; эпоха {cfg.samples_per_epoch} обр.", flush=True)
    # --- проверка: фиксированные подвыборки по источникам (RSF — 4000 статьи)
    val, vmeta = {}, {}
    for src in counts:
        if src == "rsf":
            paths = set(pd.read_csv(RSF_VAL, usecols=["path"]).path)
            va = mf["rsf"][mf["rsf"].path.isin(paths)].reset_index(drop=True)
            if cfg.dry:
                va = va.head(cfg.val_per_source)
        else:
            va = _sample(mf[src][mf[src].split == "val"], cfg.val_per_source, cfg.seed + 1)
        data = decode(dataset(src, va, False, cfg), cfg.workers)
        if data is not None:
            val[src], vmeta[src] = data, va
    print("  проверка:", {k: len(v[0]) for k, v in val.items()}, f"({time.time() - t_all:.0f} с)", flush=True)
    # --- набор журнала
    # общий для всех прогонов E7 набор выбирается один раз при полных манифестах; dry/smoke — свой файл
    lset = select_logging_set(mf, ROOT / "runs/E7/logging_set.json" if cfg.stage == "E7"
                              else ROOT / "runs" / cfg.stage / "logging_set_e7.json")
    img = {}
    for src, idx in lset["images"].items():
        if src in counts and idx:
            rows = rows_by_keys(src, mf[src], idx)
            data = decode(dataset(src, rows, False, cfg), min(cfg.workers, 2))
            if data is not None:
                img[src] = (data, [f"{r.station} {str(r.time)[:16]} {r.get('daynight', '')}" + (" ВОЗМ" if r.get("disturbed", 0) == 1 else "")
                                   for _, r in rows.iterrows()])
    days = {}
    for src, dl_ in lset["days"].items():
        if src not in counts:
            continue
        for d in dl_:
            df = mf[src]
            rows = df[(df.station.astype(str) == d["station"]) & (pd.to_datetime(df.time).dt.strftime("%Y-%m-%d") == d["date"])]
            rows = rows.sort_values("time").reset_index(drop=True)
            if cfg.dry:
                rows = rows.head(8)
            data = decode(dataset(src, rows, False, cfg), min(cfg.workers, 2))
            if data is not None:
                days[f"{src}_{d['date']}_{'возм' if d['disturbed'] else 'спок'}"] = (src, rows, data)
    print(f"  журнал: изображений {sum(len(v[1]) for v in img.values())}, суток {len(days)}", flush=True)
    # --- сеть
    ck = torch.load(ROOT / cfg.init, map_location=dev, weights_only=False)
    c0 = ck["cfg"]
    net = UNet(2, len(canon.CLASSES), base=c0["base"], depth=c0["depth"], norm=c0.get("norm", "batch"),
               dropout=c0.get("dropout", 0.0), skip=c0.get("skip", True), coords=False, profile=True).to(dev)
    net.load_state_dict(ck["state_dict"])
    opt = torch.optim.Adam(net.parameters(), cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs), eta_min=cfg.lr / 100)
    amp = torch.amp.GradScaler(enabled=(cfg.amp and dev.type == "cuda"))
    ce = nn.CrossEntropyLoss(weight=torch.tensor(T.CE_WEIGHTS, device=dev))
    bce = nn.BCEWithLogitsLoss()
    h_frac = torch.linspace(0, 1, canon.NH, device=dev)
    span100 = (canon.H_MAX - canon.H_MIN) / 100.0
    logic_kind = None if cfg.variant == "baseline" else cfg.variant
    print(f"  U-Net {n_params(net)} параметров, старт {cfg.init} (эпоха {ck.get('epoch')}), вариант {cfg.variant}", flush=True)

    def epoch_eval(ep):
        m = {}
        for src, data in val.items():
            ms, _, _ = evaluate(net, data, vmeta[src], dev)
            m.update({f"val/{src}/{k}": v for k, v in ms.items()})
        meds = [m[f"val/{s}/foF2_med"] for s in val if np.isfinite(m.get(f"val/{s}/foF2_med", np.nan))]
        m["val/mean/foF2_med"] = float(np.mean(meds)) if meds else np.nan
        m["val/mean/foF2_gross"] = float(np.nanmean([m.get(f"val/{s}/foF2_gross", np.nan) for s in val]))
        if ep % cfg.images_every == 0 or ep == cfg.epochs - 1 or ep < 0:
            (rundir / "png").mkdir(parents=True, exist_ok=True)
            for src, ((X, Y, P, R), titles) in img.items():
                pm, _, _ = T.predict(net, X, dev, profile=True)
                log.ionograms(f"ionograms/{src}", X.numpy(), Y.numpy(), pm, max(ep, 0), titles=titles,
                              save=rundir / "png" / f"ionograms_{src}_ep{max(ep, 0):02d}.png")
        for key, (src, rows, data) in days.items():
            _, _, f_pred = evaluate(net, data, rows, dev)
            t = pd.to_datetime(rows.time)
            log.track(f"track/{key}", (t.dt.hour + t.dt.minute / 60).values, {"метка (эталон)": data[3][:, 0].numpy(), "сеть": f_pred},
                      max(ep, 0), title=key)
        return m

    m0 = epoch_eval(-1)                                    # исходная сеть статьи — точка отсчёта
    log.scalars({k: v for k, v in m0.items()}, 0, prefix="0_start/")
    print("  старт (сеть статьи): " + " ".join(f"{s} {m0.get(f'val/{s}/foF2_med', np.nan):.3f}/{m0.get(f'val/{s}/foF2_gross', np.nan):.1%}"
                                               for s in val), flush=True)
    best, hist = dict(value=float("inf"), epoch=-1), []
    # постоянные воркеры создаются при первой итерации: объекты родителя — в постоянное поколение сборщика, чтобы
    # его обход в воркерах не копировал их страницы (copy-on-read после fork; рост памяти E7 2026-12-04)
    gc.collect(); gc.freeze()
    for ep in range(cfg.epochs):
        sampler.set_epoch(ep)
        net.train(); t_ep = time.time(); n = 0
        sums = {"CE": 0.0, "logic": 0.0, "prof": 0.0}
        for step, (x, y, p, _r) in enumerate(dl):
            if cfg.max_steps and step >= cfg.max_steps:
                break
            x, y, p = T.to_input(x, dev), y.to(dev, non_blocking=True).long(), p.to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=amp.is_enabled()):
                lg, pr = net(x, profile=True)
                loss_ce = ce(lg, y)
            loss = loss_ce
            if logic_kind:
                l_logic, _ = logic.vertical_logic(lg.float(), logic_kind)
                loss = loss + cfg.lam * l_logic
                sums["logic"] += l_logic.item() * len(x)
            pr = pr.float(); valid = torch.isfinite(p)
            l1 = (pr[:, 0] - torch.nan_to_num(p)).abs()[valid].mean() if valid.any() else lg.sum() * 0
            has = valid.any(1)
            hm_t = (valid.float() * h_frac).amax(1)
            l_hm = (pr[:, 2, 0] - hm_t).abs()[has].mean() * span100 if has.any() else lg.sum() * 0
            l_prof = l1 + 0.2 * bce(pr[:, 1], valid.float()) + l_hm
            loss = loss + cfg.lam_prof * l_prof
            opt.zero_grad(set_to_none=True)
            amp.scale(loss).backward(); amp.step(opt); amp.update()
            sums["CE"] += loss_ce.item() * len(x); sums["prof"] += l_prof.item() * len(x); n += len(x)
            if cfg.dry:
                print(f"  dry: x {tuple(x.shape)} y {tuple(y.shape)} p {tuple(p.shape)} CE {loss_ce.item():.3f} loss {loss.item():.3f}", flush=True)
        t_train = time.time() - t_ep
        sched.step()
        m = {"train/CE": sums["CE"] / max(n, 1), "train/prof": sums["prof"] / max(n, 1), "train/lr": opt.param_groups[0]["lr"],
             "time/train_s": t_train, "time/samples_per_s": n / max(t_train, 1e-9)}
        if logic_kind:
            m["train/logic"] = sums["logic"] / max(n, 1)
        t_ev = time.time()
        m.update(epoch_eval(ep))
        m["time/eval_s"] = time.time() - t_ev
        log.scalars({k: v for k, v in m.items()}, ep); log.row(m | {"epoch": ep}, ep); hist.append(m)
        ckpt = {"state_dict": net.state_dict(), "cfg": c0 | {"variant": cfg.variant}, "ft_cfg": asdict(cfg), "epoch": ep, "metrics": m}
        torch.save(ckpt, rundir / "weights_last.pt")
        if np.isfinite(m["val/mean/foF2_med"]) and m["val/mean/foF2_med"] < best["value"]:
            best = dict(value=float(m["val/mean/foF2_med"]), epoch=ep)
            torch.save(ckpt, rundir / "weights.pt")
        print(f"  ep{ep}: CE {m['train/CE']:.3f} prof {m['train/prof']:.3f}" + (f" logic {m['train/logic']:.4f}" if logic_kind else "")
              + " | " + " ".join(f"{s} {m.get(f'val/{s}/foF2_med', np.nan):.3f}/{m.get(f'val/{s}/foF2_gross', np.nan):.1%}" for s in val)
              + f" | средн. {m['val/mean/foF2_med']:.3f} | {t_train:.0f}+{m['time/eval_s']:.0f} с, {m['time/samples_per_s']:.0f} обр/с", flush=True)
    summary = {"run": cfg.run, "stage": cfg.stage, "variant": cfg.variant, "train_counts": counts, "params": n_params(net),
               "start": m0, "best_epoch": best["epoch"], "best": hist[best["epoch"]] if best["epoch"] >= 0 else {},
               "last": hist[-1] if hist else {}, "time_total_s": time.time() - t_all}
    (rundir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    try:
        log.w.add_hparams({k: v for k, v in asdict(cfg).items() if isinstance(v, (int, float, str, bool))},
                          {f"hparam/{k.replace('/', '_')}": float(v) for k, v in summary["best"].items()
                           if k.startswith("val/") and k.endswith(("foF2_med", "foF2_gross")) and np.isfinite(v)}, run_name=".")
    except Exception as e:
        print("  hparams не записаны:", e, flush=True)
    log.close()
    print(f"[{cfg.stage}/{cfg.run}] готово за {time.time() - t_all:.0f} с, лучшая эпоха {best['epoch']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "test", "tracks"])
    for k, v in asdict(FTConfig()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", action="store_true", default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs", default="u_lognorm,u_base", help="tracks: прогоны E7 через запятую (на рисунке — первые два)")
    a = vars(ap.parse_args())
    cmd, smoke, runs = a.pop("cmd"), a.pop("smoke"), a.pop("runs")
    cfg = FTConfig(**a)
    if smoke:
        cfg.limit, cfg.epochs, cfg.samples_per_epoch, cfg.val_per_source, cfg.stage = 200, 1, 2000, 100, "smoke"
    if cmd == "train":
        train(cfg)
    elif cmd == "test":
        from pyon.finetune_test import run_test
        run_test(cfg)
    else:
        from pyon.finetune_test import run_tracks
        run_tracks(cfg, [r for r in runs.split(",") if r])


if __name__ == "__main__":
    main()
