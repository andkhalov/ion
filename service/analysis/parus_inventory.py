"""parus_inventory.py — опись годовых архивов «Парус-А» (parus/<год>.zip) без их скачивания.

Оглавление zip читается по Range через даталоадер (analysis.s3io.RangeFile); из каждого года
читается один паспорт сеанса (<id>.csv) — станция, решётка частот и высот.
Вывод: local/analysis/parus_inventory.json. Запуск (из service/): .venv/bin/python -m analysis.parus_inventory
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from analysis.s3io import RangeFile, ls

OUT = Path("local/analysis/parus_inventory.json")


def main():
    years = sorted(f["name"] for f in ls("parus")["files"] if f["name"].endswith(".zip"))
    res = []
    for zname in years:
        z = zipfile.ZipFile(RangeFile(f"parus/{zname}"))
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        ids = Counter()
        kinds = Counter()
        for nm in names:
            m = re.match(r".*/(\d+)(.*)\.(bin|csv)$", nm)
            if not m:
                kinds["other"] += 1
                continue
            ids[m.group(1)] += 1
            kinds[(m.group(2) or "") + "." + m.group(3)] += 1
        first_csv = next(nm for nm in names if re.match(r".*/\d+\.csv$", nm))
        meta = next(csv.DictReader(io.StringIO(z.read(first_csv).decode("utf-8", "replace"))))
        row = {"zip": zname, "members": len(names), "soundings": sum(1 for k in ids if True),
               "raw_bin": kinds.get(".bin", 0), "scaled_csv": kinds.get("_sc.csv", 0),
               "traces": {k: v for k, v in kinds.items() if k.startswith("_trace")},
               "station_id": meta.get("station_id"), "lat": meta.get("latitude"), "lon": meta.get("longitude"),
               "freq_khz": [meta.get("freq_min"), meta.get("freq_max"), meta.get("count_freq")],
               "height_m": [meta.get("height_min"), meta.get("height_max"), meta.get("height_step")],
               "first_time": meta.get("time_sound")}
        res.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
