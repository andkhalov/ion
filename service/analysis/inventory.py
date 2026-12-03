"""inventory.py — опись хранилища ионограмм `ionogram` по manifest.sqlite (анализ данных, этап 0).

Один последовательный проход по таблице files (64,7 млн строк, только чтение) → счётчики:
источник × формат (по расширению), станция × год × формат для Digisonde, станция × год для
картинок ИПГ, площадка × вид × формат для IPS (au). Вывод: local/analysis/inventory.json.

Запуск (из service/): .venv/bin/python -m analysis.inventory [путь к manifest.sqlite]
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

DB = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/s3/manifest.sqlite")
OUT = Path("local/analysis/inventory.json")


def ext_of(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[-1].upper() if "." in base else "(none)"


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    by_src = defaultdict(lambda: [0, 0])          # (top, src) -> [n, bytes]
    by_ext = defaultdict(lambda: [0, 0])          # (top, src, ext) -> [n, bytes]
    digi = Counter()                              # (src, station, year, ext) -> n
    ipg = Counter()                               # (station, year) -> n
    au = Counter()                                # (site, kind, ext) -> n
    t0, n = time.time(), 0
    cur = con.execute("SELECT path, size FROM files")
    while rows := cur.fetchmany(200_000):
        for path, size in rows:
            n += 1
            p = path.split("/")
            top = p[0]
            src = p[1] if len(p) > 2 else ""
            e = ext_of(path)
            a = by_src[(top, src)]; a[0] += 1; a[1] += size
            b = by_ext[(top, src, e)]; b[0] += 1; b[1] += size
            if top == "Digisonde" and src in ("ftp.ngdc.noaa.gov", "giro.uml.edu") and len(p) > 4:
                digi[(src, p[2], p[3], e)] += 1
            elif top == "ipg-pics-ig" and len(p) > 3:
                ipg[(p[1], p[2])] += 1
            elif top == "au" and src == "data" and len(p) > 4:
                au[(p[2], p[3], e)] += 1
        print(f"{n:,} rows, {time.time() - t0:.0f} s", flush=True)
    j = lambda d: [list(k) + (v if isinstance(v, list) else [v]) for k, v in sorted(d.items())]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": n, "by_src": j(by_src), "by_ext": j(by_ext), "digisonde": j(digi),
                               "ipg": j(ipg), "au": j(au)}, ensure_ascii=False))
    print("written", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
