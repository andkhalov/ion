# -*- coding: utf-8 -*-
"""
corpus7.py — корпус этапа E7 (research/09-finetune.md §2–3): размеченные пары из хранилища `ionogram`
(опись `data/s3/manifest.sqlite`) и архивов «Паруса» (`data/parus/zips`), загрузка в `data/e7/raw/`
(зеркало исходных путей хранилища), манифесты с разбиением по суткам целиком.

Источники:
  giro     картинка портала GIRO DIDBase ↔ SAO NOAA той же станции (±150 с)
  ion2png  NOAA image/*_IO.PNG (DB049, макет Lowell) ↔ scaled/*.SAO (±180 с)
  dias     NOAA image/*_IO.PNG (MO155, макет DIAS) ↔ scaled/*.SAO (±180 с)
  parus    сеанс «Паруса» со следом F2o (читается прямо из zip, загрузка не нужна)
  ipg      картинка ИПГ 34502 ↔ сеанс «Паруса» со следом F2o (точное совпадение времени)

CLI (из корня проекта):
  python -m pyon.corpus7 pairs                       списки пар → data/e7/pairs_<источник>.csv
  python -m pyon.corpus7 download [--source S] [--par 8] [--method direct|bundle]   недостающие файлы
  python -m pyon.corpus7 manifest                    манифесты с разбиением → data/e7/manifest_<источник>.csv
"""
from __future__ import annotations

import argparse
import bisect
import csv
import io
import re
import sqlite3
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data/s3/manifest.sqlite"
E7 = ROOT / "data/e7"
RAW = E7 / "raw"
PARUS_ZIPS = ROOT / "data/parus/zips"
NOAA, GIRO = "Digisonde/ftp.ngdc.noaa.gov", "Digisonde/giro.uml.edu"
SOURCES = ("giro", "ion2png", "dias", "parus", "ipg")
PNG_STATIONS = {"DB049": "ion2png", "MO155": "dias"}        # макет картинок NOAA по станции (опись 2026-12-04)
GIRO_TEST_STATION = "IR352"                                  # H2: станция целиком в тесте
_STEM = re.compile(r"([A-Z0-9]{5})_(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


def _con():
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def _files(con, prefix: str):
    return [p for (p,) in con.execute("SELECT path FROM files WHERE path >= ? AND path < ?", (prefix, prefix + "￿"))]


def stem_time(stem: str) -> datetime:
    m = _STEM.search(stem)
    y, d, hh, mi, ss = map(int, m.groups()[1:])
    return datetime(y, 1, 1) + timedelta(days=d - 1, hours=hh, minutes=mi, seconds=ss)


def _nearest(ts: list, t: datetime, tol_s: float):
    j = bisect.bisect_left(ts, t)
    best = None
    for k in (j - 1, j):
        if 0 <= k < len(ts):
            dt = abs((ts[k] - t).total_seconds())
            if dt <= tol_s and (best is None or dt < best[1]):
                best = (k, dt)
    return best


def _sao_index(con, station: str):
    rows = sorted((stem_time(p.rsplit("/", 1)[1]), p) for p in _files(con, f"{NOAA}/{station}/")
                  if p.upper().endswith(".SAO") and _STEM.search(p.rsplit("/", 1)[1]))
    return [t for t, _ in rows], [p for _, p in rows]


def pairs_giro(con) -> list[dict]:
    out = []
    gst = {r[0].rsplit("/", 1)[1] for r in con.execute("SELECT path FROM dirs WHERE parent=?", (GIRO,))}
    nst = {r[0].rsplit("/", 1)[1] for r in con.execute("SELECT path FROM dirs WHERE parent=?", (NOAA,))}
    for st in sorted(gst & nst):
        ts, ps = _sao_index(con, st)
        for p in _files(con, f"{GIRO}/{st}/"):
            m = re.search(r"-(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})-(\d{2})\.png$", p)
            if not m:
                continue
            t = datetime(*map(int, m.groups()))
            hit = _nearest(ts, t, 150)
            if hit:
                out.append({"source": "giro", "station": st, "time": t.isoformat(), "img": p, "sao": ps[hit[0]], "dt_s": int(hit[1])})
    return out


def pairs_noaa_png(con) -> list[dict]:
    out = []
    for st, src in PNG_STATIONS.items():
        ts, ps = _sao_index(con, st)
        for p in _files(con, f"{NOAA}/{st}/"):
            if not p.upper().endswith("_IO.PNG"):
                continue
            t = stem_time(p.rsplit("/", 1)[1])
            hit = _nearest(ts, t, 180)
            if hit:
                out.append({"source": src, "station": st, "time": t.isoformat(), "img": p, "sao": ps[hit[0]], "dt_s": int(hit[1])})
    return out


def parus_sessions() -> list[dict]:
    """Все сеансы «Паруса»: время из паспорта, наличие следов и характеристик."""
    out = []
    for zp in sorted(PARUS_ZIPS.glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            names = z.namelist()
            by = {}
            for n in names:
                m = re.match(r".*/(\d+)(\.bin|\.csv|_sc\.csv|_trace_([A-Za-z0-9]+)\.bin)$", n)
                if m:
                    d = by.setdefault(m.group(1), {"traces": []})
                    if m.group(3):
                        d["traces"].append(m.group(3))
                    else:
                        d[m.group(2)] = n
            for sid, d in by.items():
                if ".bin" not in d or ".csv" not in d:
                    continue
                head = z.read(d[".csv"]).decode("utf-8", "replace").splitlines()
                if len(head) < 2:
                    continue
                row = dict(zip(head[0].split(","), head[1].split(",")))
                out.append({"source": "parus", "station": row.get("station_id", ""), "time": row.get("time_sound", "").replace(" ", "T"),
                            "zip": zp.name, "id": sid, "has_sc": "_sc.csv" in d, "traces": "|".join(sorted(d["traces"])),
                            "has_F2o": "F2o" in d["traces"]})
        print(zp.name, len(out), flush=True)
    return out


def pairs_ipg(con, sessions: list[dict]) -> list[dict]:
    have = set(_files(con, "ipg-pics-ig/34502/"))
    out = []
    for s in sessions:
        if s["station"] != "34502" or not s["has_F2o"] or not s["time"]:
            continue
        ts = s["time"].replace("-", "").replace(":", "").replace("T", "")
        p = f"ipg-pics-ig/34502/{ts[:4]}/34502-{ts}.png"
        if p in have:
            out.append({"source": "ipg", "station": "34502", "time": s["time"], "img": p, "zip": s["zip"], "id": s["id"]})
    return out


def _write(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(path.name, len(rows), flush=True)


def cmd_pairs():
    con = _con()
    E7.mkdir(parents=True, exist_ok=True)
    _write(pairs_giro(con), E7 / "pairs_giro.csv")
    png = pairs_noaa_png(con)
    for src in ("ion2png", "dias"):
        _write([r for r in png if r["source"] == src], E7 / f"pairs_{src}.csv")
    ses = parus_sessions()
    _write(ses, E7 / "pairs_parus.csv")
    _write(pairs_ipg(con, ses), E7 / "pairs_ipg.csv")


def _sizes(paths: list[str]) -> dict:
    """Размеры файлов по описи хранилища (для проверки целостности загрузки)."""
    con, out = _con(), {}
    for k in range(0, len(paths), 900):
        part = paths[k:k + 900]
        q = "SELECT path, size FROM files WHERE path IN (%s)" % ",".join("?" * len(part))
        out.update(dict(con.execute(q, part).fetchall()))
    return out


def cmd_download(sources, par: int, chunk: int, method: str = "direct"):
    from pyon import store
    for src in sources:
        f = E7 / f"pairs_{src}.csv"
        if src == "parus" or not f.exists():
            continue
        df = pd.read_csv(f, low_memory=False)
        cols = [c for c in ("img", "sao") if c in df]
        want = sorted({p for c in cols for p in df[c].dropna()})
        sizes = _sizes(want)
        todo = [p for p in want if not (RAW / p).exists() or (RAW / p).stat().st_size != sizes.get(p, -1)]
        print(f"[{src}] нужно {len(want)}, нет или не того размера {len(todo)}", flush=True)
        if method == "direct":                       # прямой S3 по описи (2026-12-04: /bundle рвётся на разреженных выборках)
            n, nb = store.download_direct(todo, RAW, DB, workers=par, merge_gap=64 << 10,
                                          log=lambda m: print(f"[{src}]{m}", flush=True))
            print(f"[{src}] готово: {n} файлов, {nb / 1e9:.2f} ГБ", flush=True)
            continue
        t0, done, nb, failed = time.time(), 0, 0, []
        parts = [todo[k:k + chunk] for k in range(0, len(todo), chunk)]

        def job(ps):
            for attempt in range(5):
                try:
                    return store.bundle_to_dir(ps, RAW)
                except Exception as e:                       # обрыв потока / перегрузка даталоадера
                    print(f"[{src}] пакет {ps[0]}…: попытка {attempt + 1}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                    time.sleep(10 * (attempt + 1))
            failed.append(ps[0])
            return 0, 0
        with ThreadPoolExecutor(par) as ex:
            for n, b in ex.map(job, parts):
                done += n; nb += b
                dt = time.time() - t0
                print(f"[{src}] {done}/{len(todo)} файлов, {nb / 1e9:.2f} ГБ, {done / max(dt, 1):.0f} ф/с, {nb / 1e6 / max(dt, 1):.1f} МБ/с", flush=True)
        print(f"[{src}] готово; пакетов с отказом после 5 попыток: {len(failed)}", flush=True)


# ----------------------------------------------------------------------------- манифесты и разбиение §3
def _station_coords(df_sao_paths) -> dict:
    """Широта и долгота станций из SAO (группа 1: гирочастота, наклонение, широта, долгота E)."""
    from pyon import digi_formats as dfm
    out = {}
    for st, p in df_sao_paths:
        try:
            g = np.asarray(dfm.read_sao(RAW / p).get("geophys_const", []), float)
            out[st] = (float(g[2]), float(g[3]) % 360, float(g[0]))
        except Exception:
            pass
    return out


def _local_hour(t: pd.Series, lon: float) -> pd.Series:
    return (t.dt.hour + t.dt.minute / 60 + lon / 15.0) % 24


def _last_days_to_val(df: pd.DataFrame, keys: list, frac: float = 0.10) -> pd.Series:
    """Внутри каждой группы keys — последние frac суток → 'val' (сутки целиком)."""
    split = pd.Series("train", index=df.index)
    for _, g in df.groupby(keys):
        days = np.sort(g.date.unique())
        cut = days[int(np.floor(len(days) * (1 - frac)))] if len(days) >= 10 else None
        if cut is not None:
            split.loc[g.index[g.date >= cut]] = "val"
    return split


def cmd_manifest():
    from pyon.manifest import AP_STORM, KP_STORM, load_geomag
    geo = load_geomag()
    for src in SOURCES:
        f = E7 / f"pairs_{src}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, low_memory=False)
        if src == "parus":
            df = df[df.has_F2o.astype(bool)].copy()
        t = pd.to_datetime(df.time, errors="coerce")
        df = df[t.notna()].copy(); t = t[t.notna()]
        df["date"] = t.dt.strftime("%Y-%m-%d"); df["year"] = t.dt.year; df["month"] = t.dt.month
        if "img" in df:                                                     # только загруженные пары
            ok = np.array([(RAW / p).exists() for p in df.img])
            if "sao" in df:
                ok &= np.array([(RAW / p).exists() for p in df.sao])
            df, t = df[ok].copy(), t[ok]
        if src in ("giro", "ion2png", "dias"):
            coords = _station_coords(df.groupby("station").sao.first().items())
            df["lat"] = df.station.map(lambda s: coords.get(s, (np.nan,) * 3)[0])
            df["lon"] = df.station.map(lambda s: coords.get(s, (np.nan,) * 3)[1])
            df["gyro"] = df.station.map(lambda s: coords.get(s, (np.nan,) * 3)[2])
        else:
            df["lat"], df["lon"], df["gyro"] = 55.49, 37.29, 1.286          # Троицк; f_B — MO155 (corpus)
        lt = _local_hour(t.loc[df.index], df.lon.fillna(0).values)
        df["daynight"] = np.where(df.lon.notna(), np.where((lt >= 6) & (lt < 18), "day", "night"), "unknown")
        if geo is not None:
            for col in ("Ap", "Kp_max"):
                df[col] = df.date.map(geo[col])
            df["disturbed"] = ((df.Ap >= AP_STORM) | (df.Kp_max >= KP_STORM)).astype(int)
        if src in ("giro", "ion2png", "dias"):                             # сначала тест, затем проверка из остатка
            test = pd.Series("", index=df.index)
            if src == "giro":
                test[df.station == GIRO_TEST_STATION] = "test_station"
                test[(df.station == "DB049") & (df.year == 2016)] = "test"
            elif src == "ion2png":
                test[df.year.isin([2015, 2016])] = "test"
            else:
                test[df.year >= 2018] = "test"
            rest = df[test == ""]
            df["split"] = test
            df.loc[rest.index, "split"] = _last_days_to_val(rest, ["station"] if src != "ion2png" else ["year"])
        else:                                                                # parus, ipg
            df["split"] = "train"
            df.loc[df.year == 2023, "split"] = "val"
            df.loc[df.year >= 2024, "split"] = "test"
            df.loc[df.year.isin([2018, 2019]) & (df.month >= 10), "split"] = "test_regime"
            df.loc[df.year < 2011, "split"] = "unused"
        out = E7 / f"manifest_{src}.csv"
        df.sort_values(["station", "time"]).to_csv(out, index=False)
        print(src, len(df), df.split.value_counts().to_dict(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pairs", "download", "manifest"])
    ap.add_argument("--source", default="giro,ion2png,dias,ipg")
    ap.add_argument("--par", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--method", choices=["direct", "bundle"], default="direct")
    a = ap.parse_args()
    if a.cmd == "pairs":
        cmd_pairs()
    elif a.cmd == "download":
        cmd_download(a.source.split(","), a.par, a.chunk, a.method)
    else:
        cmd_manifest()


if __name__ == "__main__":
    sys.exit(main())
