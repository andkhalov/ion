"""samples.py — образцы входов сервиса: по 5 сеансов каждого поддерживаемого формата (service/samples/<формат>/).

Сеансы взяты из частей корпуса, не участвовавших в обучении: проверочная часть статьи (RSF, SBF) и тестовые
периоды дообучения E7 (картинки, «Парус-А»; research/09-finetune.md §3). К каждому сеансу приложена
эталонная разметка того же сеанса (SAO ARTIST или _sc.csv «Паруса»), имя которой совпадает с именем входа —
сервис сам сопоставит их и покажет расхождение. Отбор детерминированный (зерно 0).

  python -m ionsvc.samples build       собрать каталог из корпуса (data/) и записать samples.json и README.md
  catalog(), session_files(fmt, sid)   опись для страницы и API (/api/samples)
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                 # laboratory/ion
DIR = Path(__file__).resolve().parents[1] / "samples"       # service/samples
CATALOG = DIR / "samples.json"
DATA, E7RAW = ROOT / "data", ROOT / "data/e7/raw"
PARUS_ZIPS = ROOT / "data/parus/zips"

FORMATS = [
    {"id": "digisonde-rsf", "title": "Digisonde RSF + SAO", "input": "RSF — сырая ионограмма DPS-4 и DPS-4D",
     "reference": "ARTIST (SAO того же сеанса)", "origin": "архив NOAA NCEI (зеркало GIRO), проверочная часть корпуса статьи"},
    {"id": "digisonde-sbf", "title": "Digisonde SBF + SAO", "input": "SBF — сырая ионограмма DPS-4 (Рим, RO041)",
     "reference": "ARTIST (SAO того же сеанса)", "origin": "архив NOAA NCEI, проверочная часть корпуса статьи"},
    {"id": "parus-a", "title": "«Парус-А»: .bin + паспорт + разметка", "input": "<id>.bin — сырая ионограмма, <id>.csv — паспорт сеанса",
     "reference": "автоскейлинг «Паруса» (<id>_sc.csv, следы <id>_trace_*.bin)", "origin": "ИПГ, станция 34502; тестовый период E7 (2024–2025) и 2018–2019"},
    {"id": "picture-ipg", "title": "Картинка ИПГ + разметка «Паруса»", "input": "PNG с ipg.geospace.ru (те же сеансы, что parus-a)",
     "reference": "автоскейлинг «Паруса» того же сеанса (_sc.csv переименован под имя картинки)", "origin": "ipg.geospace.ru; тестовый период E7"},
    {"id": "picture-giro", "title": "Картинка портала GIRO DIDBase + SAO", "input": "PNG портала DIDBase (макет Lowell, 900×600)",
     "reference": "ARTIST (SAO того же сеанса, переименован под имя картинки)", "origin": "GIRO, Lowell DIDBase; тест E7: DB049 2016 и станция IR352, которой не было в обучении"},
    {"id": "picture-ion2png", "title": "Картинка NOAA Ion2Png + SAO", "input": "PNG …_IO.PNG из архива NOAA (макет Lowell)",
     "reference": "ARTIST (SAO того же сеанса)", "origin": "архив NOAA NCEI, DB049 (Дурб, Бельгия); тест E7: 2015–2016"},
    {"id": "picture-dias", "title": "Картинка NOAA DIAS + SAO", "input": "PNG …_IO.PNG из архива NOAA (макет DIAS, MO155)",
     "reference": "ARTIST (SAO ближайшего сеанса, ≤ 60 с; переименован под имя картинки)", "origin": "архив NOAA NCEI, MO155 (Москва); тест E7 (снимки 2018–2019)"},
]
FMT = {f["id"]: f for f in FORMATS}


def catalog() -> dict:
    return json.loads(CATALOG.read_text()) if CATALOG.exists() else {"formats": []}


def session_files(fmt: str, sid: str) -> list[Path]:
    for f in catalog()["formats"]:
        if f["id"] == fmt:
            for s in f["sessions"]:
                if s["id"] == sid:
                    return [DIR / fmt / x["name"] for x in s["files"]]
    raise KeyError(f"{fmt}/{sid}")


# ── отбор ─────────────────────────────────────────────────────────────────────────────────────────────────

def _pick(df, rng, n: int = 1, note: str = ""):
    if not len(df):
        raise ValueError(f"нет кандидатов: {note}")
    return df.iloc[np.sort(rng.choice(len(df), size=min(n, len(df)), replace=False))]


def _digisonde_rows(rng):
    import pandas as pd
    m = pd.read_csv(DATA / "manifest.csv", usecols=["path", "sao", "station", "time", "fmt", "foF2", "foF1", "foE", "foEs",
                                                     "daynight", "disturbed", "split"])
    m = m[(m.split == "val") & m.foF2.notna()]
    m["month"], m["hour"] = m.time.str[5:7].astype(int), m.time.str[11:13].astype(int)
    st = lambda c, y: m[(m.station == c) & (m.time.str[:4] == y)]
    rsf = [("MO155 зимний день: F2, F1 и E", st("MO155", "2019").query("month in (1, 2, 12) and foF1 == foF1 and foE == foE and daynight == 'day'")),
           ("MO155 август, день: F1 и спорадический E", st("MO155", "2018").query("month == 8 and foF1 == foF1 and foEs == foEs and 8 <= hour <= 12")),
           ("JI91J экватор, день", st("JI91J", "2022").query("daynight == 'day'")),
           ("JR055 DPS-4D, ночь", st("JR055", "2022").query("hour <= 2 or hour >= 22")),
           ("PQ052 DPS-4D, вечер", st("PQ052", "2022").query("17 <= hour <= 19"))]
    sbf = [("RO041 утро", st("RO041", "2022").query("6 <= hour <= 7")),
           ("RO041 полдень: F1 и E", st("RO041", "2022").query("10 <= hour <= 12 and foF1 == foF1 and foE == foE")),
           ("RO041 день: спорадический E", st("RO041", "2022").query("foEs == foEs and 9 <= hour <= 16")),
           ("RO041 вечер", st("RO041", "2022").query("18 <= hour <= 20")),
           ("RO041 ночь", st("RO041", "2022").query("daynight == 'night' and (hour <= 2 or hour >= 22)"))]
    return [(note, _pick(q, rng, note=note).iloc[0]) for note, q in rsf], [(note, _pick(q, rng, note=note).iloc[0]) for note, q in sbf]


def _e7(src: str):
    import pandas as pd
    need = {"station", "time", "img", "sao", "dt_s", "year", "split", "daynight", "disturbed", "zip", "id", "has_sc", "has_F2o"}
    m = pd.read_csv(DATA / f"e7/manifest_{src}.csv", low_memory=False, dtype={"station": str}, usecols=lambda c: c in need)
    m["hour"] = m.time.str[11:13].astype(int)
    m["month"] = m.time.str[5:7].astype(int)
    return m


def _has_f2(ref: dict) -> bool:
    v = (ref or {}).get("foF2")
    return isinstance(v, (int, float)) and bool(np.isfinite(v))


# ── сборка ────────────────────────────────────────────────────────────────────────────────────────────────

def _copy(src: Path, dst: Path, out: list):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    out.append({"name": dst.name, "size": dst.stat().st_size, "from": str(src.relative_to(ROOT))})


def _write(data: bytes, dst: Path, out: list, origin: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    out.append({"name": dst.name, "size": dst.stat().st_size, "from": origin})


def _ref_summary(files: list[Path]) -> dict:
    """Эталонные характеристики сеанса (для README и страницы): SAO → ARTIST, _sc.csv → «Парус»."""
    from ionsvc import formats, parus
    for p in files:
        if p.suffix.upper() == ".SAO":
            ref = formats.sao_reference(p.read_bytes())[0]
            break
        if p.name.endswith("_sc.csv"):
            ref = parus.parse_scaled(p.read_text("utf-8", "replace"))
            break
    else:
        return {}
    out = {}
    for k in ("foF2", "foF1", "foE", "foEs", "hF"):
        v = ref.get(k)
        if isinstance(v, (int, float)) and np.isfinite(v):
            out[k] = round(float(v), 2) if k != "hF" else int(round(float(v)))
    return out


def build(seed: int = 0) -> dict:
    from ionsvc import formats
    from pyon import parus as pparus
    rng = np.random.default_rng(seed)
    if DIR.exists():
        for f in FORMATS:
            shutil.rmtree(DIR / f["id"], ignore_errors=True)
    cat = {"built": datetime.now().astimezone().isoformat(timespec="seconds"), "seed": seed, "formats": []}
    sessions = {f["id"]: [] for f in FORMATS}

    rsf, sbf = _digisonde_rows(rng)
    for fmt, rows in (("digisonde-rsf", rsf), ("digisonde-sbf", sbf)):
        for note, r in rows:
            files = []
            raw, sao = ROOT / r["path"], ROOT / r["sao"]
            _copy(raw, DIR / fmt / raw.name, files)
            _copy(sao, DIR / fmt / sao.name, files)
            sessions[fmt].append({"id": formats.stem_of(raw.name), "station": r["station"], "time": r["time"], "note": note,
                                  "files": files})

    # «Парус-А» и картинки ИПГ тех же сеансов
    pm = _e7("parus")
    pm = pm[pm.has_sc & pm.has_F2o.astype(bool)]
    picks = [("день, весна 2024", pm.query("split == 'test' and year == 2024 and month in (3, 4) and 9 <= hour <= 11")),
             ("летний полдень 2024", pm.query("split == 'test' and year == 2024 and month in (6, 7) and 10 <= hour <= 13")),
             ("вечер, осень 2024", pm.query("split == 'test' and year == 2024 and month in (9, 10) and 16 <= hour <= 18")),
             ("ночь, зима 2025", pm.query("split == 'test' and year == 2025 and month in (1, 2) and (hour <= 2 or hour >= 22)")),
             ("2019, период со сменой режима «Паруса» (провалы сети статьи)", pm.query("split == 'test_regime' and year == 2019 and 9 <= hour <= 14"))]
    ipg = _e7("ipg")
    for note, q in picks:
        q = q[q.id.isin(ipg.id)]
        import zipfile
        for _, r in _pick(q, rng, n=40, note=note).sample(frac=1, random_state=seed).iterrows():
            zname, sid, year = r["zip"], str(int(r["id"])), str(r["zip"]).split(".")[0]
            with zipfile.ZipFile(PARUS_ZIPS / zname) as z:
                if _has_f2(pparus.parse_scaled(z.read(f"{year}/{sid}_sc.csv").decode("utf-8", "replace"))):
                    break
        files = []
        with zipfile.ZipFile(PARUS_ZIPS / zname) as z:
            names = set(z.namelist())
            members = [f"{year}/{sid}.bin", f"{year}/{sid}.csv", f"{year}/{sid}_sc.csv"] + \
                      sorted(n for n in names if n.startswith(f"{year}/{sid}_trace_"))
            for mbr in members:
                if mbr in names:
                    _write(z.read(mbr), DIR / "parus-a" / mbr.split("/", 1)[1], files, f"data/parus/zips/{zname}:{mbr}")
            sc, traces = z.read(f"{year}/{sid}_sc.csv"), {n: z.read(n) for n in members if "_trace_" in n}
        sessions["parus-a"].append({"id": sid, "station": r["station"], "time": r["time"], "note": note, "files": files})
        im = ipg[(ipg.id == r["id"]) & (ipg.zip == zname)].iloc[0]
        img = E7RAW / im["img"]
        pfiles = []
        _copy(img, DIR / "picture-ipg" / img.name, pfiles)
        stem = formats.stem_of(img.name)
        _write(sc, DIR / "picture-ipg" / f"{stem}_sc.csv", pfiles, f"data/parus/zips/{zname}:{year}/{sid}_sc.csv")
        for n, b in traces.items():
            _write(b, DIR / "picture-ipg" / f"{stem}{n.split(sid, 1)[1]}", pfiles, f"data/parus/zips/{zname}:{n}")
        sessions["picture-ipg"].append({"id": stem, "station": r["station"], "time": im["time"], "note": note + f" (сеанс «Паруса» {sid})",
                                        "files": pfiles})

    # картинки Lowell (GIRO DIDBase, Ion2Png) и DIAS + SAO того же сеанса
    def pictures(fmt, src, specs):
        m = _e7(src)
        for note, q in specs(m):
            for _, r in _pick(q, rng, n=40, note=note).sample(frac=1, random_state=seed).iterrows():
                if _has_f2(formats.sao_reference((E7RAW / r["sao"]).read_bytes())[0]):
                    break                                       # эталон с foF2 — иначе сравнивать нечего
            img, sao = E7RAW / r["img"], E7RAW / r["sao"]
            files = []
            _copy(img, DIR / fmt / img.name, files)
            stem = formats.stem_of(img.name)
            _copy(sao, DIR / fmt / f"{stem}.SAO", files)
            sessions[fmt].append({"id": stem, "station": r["station"], "time": r["time"], "note": note, "files": files,
                                  "sao_original": sao.name})

    pictures("picture-giro", "giro", lambda m: [
        ("DB049 летний день", m.query("split == 'test' and month in (6, 7) and 10 <= hour <= 13")),
        ("DB049 зимний день", m.query("split == 'test' and month in (1, 12) and 10 <= hour <= 13")),
        ("DB049 ночь", m.query("split == 'test' and (hour <= 2 or hour >= 22)")),
        ("IR352 Иркутск: станции не было в обучении, точность ниже (отчёт E7, H2)", m.query("split == 'test_station' and 4 <= hour <= 8")),
        ("IR352 Иркутск, вечер по местному времени", m.query("split == 'test_station' and 12 <= hour <= 14"))])
    pictures("picture-ion2png", "ion2png", lambda m: [
        ("DB049 2015, день", m.query("split == 'test' and year == 2015 and dt_s == 0 and 10 <= hour <= 13")),
        ("DB049 2015, утро", m.query("split == 'test' and year == 2015 and dt_s == 0 and 6 <= hour <= 8")),
        ("DB049 2016, вечер", m.query("split == 'test' and year == 2016 and dt_s == 0 and 17 <= hour <= 19")),
        ("DB049 2016, ночь", m.query("split == 'test' and year == 2016 and dt_s == 0 and (hour <= 2 or hour >= 22)")),
        ("DB049 2016, возмущённые сутки", m.query("split == 'test' and year == 2016 and dt_s == 0 and disturbed == 1 and 9 <= hour <= 15"))])
    pictures("picture-dias", "dias", lambda m: [
        ("MO155 2018, день", m.query("split == 'test' and year == 2018 and 8 <= hour <= 11")),
        ("MO155 2019, летний полдень", m.query("split == 'test' and year == 2019 and month == 6 and 9 <= hour <= 12")),
        ("MO155 2018, вечер", m.query("split == 'test' and year == 2018 and 15 <= hour <= 17")),
        ("MO155 2019, ночь", m.query("split == 'test' and year == 2019 and (hour <= 1 or hour >= 21)")),
        ("MO155 2018, возмущённые сутки", m.query("split == 'test' and year == 2018 and disturbed == 1 and 8 <= hour <= 14"))])

    for f in FORMATS:
        for s in sessions[f["id"]]:
            s["station_name"] = formats.station_info(s["station"]).get("name")
            s["reference"] = _ref_summary([DIR / f["id"] / x["name"] for x in s["files"]])
        cat["formats"].append(f | {"sessions": sessions[f["id"]]})
    CATALOG.write_text(json.dumps(cat, ensure_ascii=False, indent=1))
    (DIR / "README.md").write_text(readme(cat), encoding="utf-8")
    return cat


def _fmt_ref(ref: dict) -> str:
    names = {"foF2": "foF2", "foF1": "foF1", "foE": "foE", "foEs": "foEs", "hF": "h′F"}
    return ", ".join(f"{names[k]} {str(v).replace('.', ',')}" + (" км" if k == "hF" else "") for k, v in ref.items()) or "—"


def readme(cat: dict) -> str:
    out = ["---", "type: reference", "status: active", "links:", "  - ../README.md", "  - ../docs/01-data.md",
           "  - ../docs/03-benchmarks.md", "  - ../../research/10-finetune-report.md", "---", "",
           "# Образцы входов сервиса ионограмм", "",
           "По пять сеансов каждого формата, который принимает сервис (`ionsvc.formats`). Сеансы взяты из частей корпуса,",
           "не участвовавших в обучении: проверочная часть корпуса статьи (RSF, SBF) и тестовые периоды дообучения E7",
           "(картинки и «Парус-А», [отчёт E7](../../research/10-finetune-report.md)). К каждому сеансу приложена эталонная",
           "разметка того же сеанса: SAO (ARTIST) или `_sc.csv` автоскейлинга «Паруса». Эталон — разметка автоскейлера,",
           "а не истина.", "",
           "**Как пользоваться.** Перетащите на страницу сервиса файлы одного сеанса, всю папку формата или zip — сервис",
           "сгруппирует файлы по общему корню имени и покажет расхождение с эталоном. На странице сервиса эти образцы",
           "собраны в блоке «Образцы»: кнопка «Разобрать» запускает разбор на сервере без загрузки файлов.", "",
           "Имена эталонных файлов у картинок изменены под имя картинки, иначе сервис не сопоставит их: у картинок GIRO",
           "и DIAS имя SAO отличается от имени картинки, у картинок ИПГ разметка «Паруса» лежит под номером сеанса.",
           "Исходные имена — в `samples.json` (поле `from`).", "",
           f"Собрано: {cat['built']}, зерно отбора {cat['seed']}: `python -m ionsvc.samples build` (из `service/`).", ""]
    for f in cat["formats"]:
        out += [f"## {f['id']} — {f['title']}", "", f"Вход: {f['input']}. Эталон: {f['reference']}. Источник: {f['origin']}.", "",
                "| сеанс | станция | время, UT | условия | эталон | файлы |", "|---|---|---|---|---|---|"]
        for s in f["sessions"]:
            st = f"{s['station_name']} ({s['station']})" if s.get("station_name") else s["station"]
            files = ", ".join(f"`{x['name']}`" for x in s["files"])
            out.append(f"| `{s['id']}` | {st} | {str(s['time'])[:16].replace('T', ' ')} | {s['note']} | {_fmt_ref(s['reference'])} | {files} |")
        out.append("")
    out += ["## Не входят", "",
            "MMM и 16C (Digisonde-256) сервис распознаёт, но не разбирает; DFT — данные дрейфа, а не ионограмма.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        c = build()
        for f in c["formats"]:
            print(f"{f['id']}: {len(f['sessions'])} сеансов, {sum(x['size'] for s in f['sessions'] for x in s['files']) // 1024} КБ")
    else:
        print(__doc__)
