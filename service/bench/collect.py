"""collect.py — выборки для бенчмарков источников из хранилища ionogram (только чтение) → local/bench/sets/<набор>/.

Наборы (отбор равномерный по суткам и часам, зерно 0; списки — из описи manifest.sqlite):
  noaa_png   картинка Ion2Png (IO.PNG) + RSF + SAO одного сеанса; MO155 2018, TR169 2012, DB049 2015 — по N;
  giro_png   картинка портала GIRO DIDBase + RSF + SAO из зеркала NOAA того же сеанса (DB049 2016) — N;
  parus      «Парус-А» 34502: .bin + .csv + _sc.csv + следы, 2012–2025 — по N/4 на год;
  ipg_png    картинка ИПГ того же сеанса для «Паруса» 2020–2025;
  colocated  «Парус» 34502 + Digisonde MO155 (RSF + SAO) в пределах ±7 мин, 2018–2019.
Нагрузка на даталоадер: последовательно, пакетами /bundle по ≤ 1000 файлов.

Запуск (из service/): .venv/bin/python -m bench.collect [--n 100]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sqlite3
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

from analysis.s3io import RangeFile, bundle
from ionsvc import config

DB = config.ION / "data/s3/manifest.sqlite"
SETS = config.LOCAL / "bench/sets"
NOAA = "Digisonde/ftp.ngdc.noaa.gov"
GIRO = "Digisonde/giro.uml.edu"
rnd = random.Random(0)


def q(con, prefix: str):
    return [p for (p,) in con.execute("select path from files where path >= ? and path < ?", (prefix, prefix + "￿"))]


def pick(items, n):
    items = sorted(items)
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(k * step + rnd.random() * step)] for k in range(n)]


def save(setname: str, groups: list[dict]):
    d = SETS / setname
    d.mkdir(parents=True, exist_ok=True)
    want = sorted({p for g in groups for p in g["files"]})
    got = {}
    for k in range(0, len(want), 1000):
        got.update(bundle(want[k:k + 1000]))
    for p, b in got.items():
        (d / Path(p).name).write_bytes(b)
    rows = []
    for g in groups:
        ok = all(p in got for p in g["files"])
        rows.append({**{k: v for k, v in g.items() if k != "files"}, "files": "|".join(Path(p).name for p in g["files"]), "ok": ok})
    with open(d / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(setname, len(rows), "сеансов,", len(got), "файлов", flush=True)


def noaa_triples(con, st: str, year: int):
    pre = f"{NOAA}/{st}/{year}/individual/"
    paths = q(con, pre)
    by = {}
    for p in paths:
        m = re.search(rf"/({st}_\d{{13}})(\.RSF|\.SBF|\.SAO|_IO\.PNG)$", p, re.I)
        if m:
            by.setdefault(m.group(1), {})[m.group(2).upper()] = p
    # картинка Ion2Png помечена началом сеанса, RSF/SAO — иногда на 1–2 мин позже: пара по ближайшему времени ±3 мин
    def t(stem):
        y, doy, hh, mi, ss = int(stem[6:10]), int(stem[10:13]), int(stem[13:15]), int(stem[15:17]), int(stem[17:19])
        return datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mi, seconds=ss)
    pngs = sorted((t(k), v["_IO.PNG"]) for k, v in by.items() if "_IO.PNG" in v)
    pt = [x for x, _ in pngs]
    import bisect
    out = {}
    for k, v in by.items():
        if not ((".RSF" in v or ".SBF" in v) and ".SAO" in v):
            continue
        v = {kk: vv for kk, vv in v.items() if kk != "_IO.PNG"}
        if pt:
            tk = t(k); j = bisect.bisect_left(pt, tk)
            near = [i for i in (j - 1, j) if 0 <= i < len(pt) and abs((pt[i] - tk).total_seconds()) <= 180]
            if near:
                v["_IO.PNG"] = pngs[min(near, key=lambda i: abs((pt[i] - tk).total_seconds()))][1]
        out[k] = v
    return out


def noaa_png(con, n):
    groups = []
    for st, year in (("MO155", 2018), ("TR169", 2009), ("DB049", 2015)):
        tri = {k: v for k, v in noaa_triples(con, st, year).items() if "_IO.PNG" in v}
        for stem in pick(tri, n):
            v = tri[stem]
            raw = v.get(".RSF") or v.get(".SBF")
            groups.append({"station": st, "stem": stem, "files": [raw, v[".SAO"], v["_IO.PNG"]]})
    save("noaa_png", groups)


def giro_png(con, n):
    tri = noaa_triples(con, "DB049", 2016)
    t2stem = {}
    for stem in tri:
        y, doy, hh, mi, ss = int(stem[6:10]), int(stem[10:13]), int(stem[13:15]), int(stem[15:17]), int(stem[17:19])
        t2stem[(datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mi, seconds=ss)).replace(second=0)] = stem
    pngs = {}
    for p in q(con, f"{GIRO}/DB049/2016/"):
        m = re.search(r"DB049-(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})-(\d{2})\.png$", p)
        if m:
            pngs[datetime(*map(int, m.groups())).replace(second=0)] = p
    both = sorted(set(pngs) & set(t2stem))
    groups = []
    for t in pick(both, n):
        v = tri[t2stem[t]]
        groups.append({"station": "DB049", "stem": t2stem[t], "time": t.isoformat(),
                       "files": [v.get(".RSF") or v.get(".SBF"), v[".SAO"], pngs[t]]})
    save("giro_png", groups)


def parus_sets(con, n_per_year):
    d = SETS / "parus"; d.mkdir(parents=True, exist_ok=True)
    rows, ipg = [], []
    for year in range(2012, 2026):
        z = zipfile.ZipFile(RangeFile(f"parus/{year}.zip"))
        names = set(z.namelist())
        ids = sorted({re.match(r".*/(\d+)_sc\.csv$", x).group(1) for x in names if x.endswith("_sc.csv")}, key=int)
        for i in pick(ids, n_per_year):
            members = [x for x in names if re.search(rf"/{i}(\.bin|\.csv|_sc\.csv|_trace_[A-Za-z0-9]+\.bin)$", x)]
            for m in members:
                (d / Path(m).name).write_bytes(z.read(m))
            meta = next(csv.DictReader(io.StringIO(z.read(f"{year}/{i}.csv").decode("utf-8", "replace"))))
            t = meta["time_sound"]
            rows.append({"station": meta["station_id"], "id": i, "year": year, "time": t,
                         "files": "|".join(sorted(Path(m).name for m in members)), "ok": True})
            if year >= 2020:
                ipg.append((i, t))
        print("parus", year, len(rows), flush=True)
    with open(d / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    groups = []
    for i, t in ipg:
        ts = datetime.fromisoformat(t).strftime("%Y%m%d%H%M%S")
        p = f"ipg-pics-ig/34502/{ts[:4]}/34502-{ts}.png"
        if con.execute("select 1 from files where path = ?", (p,)).fetchone():
            groups.append({"station": "34502", "id": i, "time": t, "files": [p]})
    save("ipg_png", groups)
    return rows


def colocated(con, parus_rows):
    tri = {}
    for year in (2018, 2019):
        tri.update(noaa_triples(con, "MO155", year))
    times = {}
    for stem in tri:
        y, doy, hh, mi, ss = int(stem[6:10]), int(stem[10:13]), int(stem[13:15]), int(stem[15:17]), int(stem[17:19])
        times[datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mi, seconds=ss)] = stem
    tl = sorted(times)
    import bisect
    groups = []
    for r in parus_rows:
        if r["year"] not in (2018, 2019):
            continue
        t = datetime.fromisoformat(r["time"])
        k = bisect.bisect_left(tl, t)
        best = min((tl[j] for j in (k - 1, k) if 0 <= j < len(tl)), key=lambda x: abs((x - t).total_seconds()), default=None)
        if best is not None and abs((best - t).total_seconds()) <= 420:
            v = tri[times[best]]
            groups.append({"station": "MO155", "parus_id": r["id"], "parus_time": r["time"], "stem": times[best],
                           "dt_s": int((best - t).total_seconds()), "files": [v.get(".RSF") or v.get(".SBF"), v[".SAO"]]})
    if groups:
        save("colocated", groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    only = set(a.only.split(",")) if a.only else None
    if not only or "noaa_png" in only:
        noaa_png(con, a.n)
    if not only or "giro_png" in only:
        giro_png(con, a.n)
    if not only or "parus" in only:
        rows = parus_sets(con, max(4, a.n // 4))
        colocated(con, rows)


if __name__ == "__main__":
    main()
