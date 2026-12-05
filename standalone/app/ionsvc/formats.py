"""formats.py — что пришло на вход (по содержимому, а не по расширению) и сборка сеансов.

Поддерживаемые входы (ВЗ):
  * Digisonde: RSF, SBF (сырые, pyon.digi_formats.read_canon) + необязательный SAO того же сеанса
    (разметка ARTIST — для сравнения и как источник гирочастоты); MMM, 16C — распознаются, но пока не
    разбираются (docs/01-data.md);
  * «Парус-А»: <id>.bin (+ <id>.csv паспорт, <id>_sc.csv разметка «Паруса», <id>_trace_*.bin следы);
  * картинки: PNG / JPEG / GIF (ionsvc.picture: макеты ИПГ и Lowell);
  * zip с любыми из перечисленных файлов.
Файлы одного сеанса группируются по общему корню имени (JI91J_2022001000000.RSF + .SAO;
479331.bin + 479331.csv + 479331_sc.csv + 479331_trace_F2o.bin).
"""
from __future__ import annotations

import io
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from ionsvc import config, parus, picture
from ionsvc.pipeline import Sounding
from pyon import canon
from pyon import digi_formats as dfm

STATIONS = json.loads((Path(__file__).parent / "data/stations.json").read_text())["stations"]
DIGI_NAME = re.compile(r"([A-Z0-9]{5})_(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


@dataclass
class Item:
    name: str
    data: bytes
    kind: str
    stem: str


def kind_of(name: str, data: bytes) -> str:
    low = name.lower()
    head = data[:16]
    if head.startswith(b"\x89PNG"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"GIF8"):
        return "gif"
    if head.startswith(b"PK\x03\x04"):
        return "zip"
    if data[:22].startswith(b"iono_key,time_sound"):
        return "parus_passport"
    if data[:16].startswith(b"fmin,fmin_q,foF2"):
        return "parus_scaled"
    if "_trace_" in low and low.endswith(".bin") and len(data) % 8 == 0:
        return "parus_trace"
    if parus.is_parus_bin(data):
        return "parus_bin"
    if len(data) >= dfm.BLOCK and len(data) % dfm.BLOCK == 0:
        try:
            fmt = dfm.parse_header(data[:dfm.HEADER_LEN]).format_name
            if fmt in ("RSF", "SBF", "MMM", "DFT"):
                return fmt.lower()
        except Exception:
            pass
    first = data[:200].split(b"\n", 1)[0].rstrip(b"\r")
    if low.endswith(".sao") or (first and len(first) % 3 == 0 and re.fullmatch(rb"[ 0-9]+", first)):
        return "sao"
    if low.endswith(".16c"):
        return "16c"
    if low.endswith(".dft"):
        return "dft"
    if low.endswith(".mmm"):
        return "mmm"
    return "unknown"


def stem_of(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"_(trace_[A-Za-z0-9]+|sc)\.(bin|csv)$", "", base)
    base = re.sub(r"_(IO|EDP)\.(png|PNG)$", "", base)
    return base.rsplit(".", 1)[0]


def expand(files: list[tuple[str, bytes]]) -> list[Item]:
    out = []
    for name, data in files:
        k = kind_of(name, data)
        if k == "zip":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                inner = [(i.filename, z.read(i)) for i in z.infolist()
                         if not i.is_dir() and i.file_size <= config.MAX_UPLOAD][:200]
            out += expand(inner)
        else:
            out.append(Item(Path(name).name, data, k, stem_of(name)))
    return out


def station_info(code: str | None) -> dict:
    return STATIONS.get(code or "", {})


def _tmp(data: bytes, suffix: str) -> Path:
    (config.LOCAL / "tmp").mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=config.LOCAL / "tmp", suffix=suffix, delete=False)
    f.write(data)
    f.close()
    return Path(f.name)


def sao_reference(data: bytes) -> tuple[dict, dict, float | None, str | None]:
    """SAO → (характеристики ARTIST в наших именах, следы O по слоям, гирочастота, время)."""
    p = _tmp(data, ".SAO")
    try:
        sao = dfm.read_sao(p)
    finally:
        p.unlink(missing_ok=True)
    sc = sao.get("scaled")
    ref = {}
    if sc is not None:
        from pyon.scaler import ARTIST_KEYS
        for ours, key in ARTIST_KEYS.items():
            v = sc.get(key, np.nan) if hasattr(sc, "get") else np.nan
            ref[ours] = float(v) if v is not None else float("nan")
    traces = {}
    for layer, key in (("F2", "F2o"), ("F1", "F1o"), ("E", "Eo"), ("Es", "Es")):
        f, h = sao.get(f"{key}_freq"), sao.get(f"{key}_vh")
        if f is not None and h is not None and len(f) and len(h):
            n = min(len(f), len(h))
            traces[layer] = (np.asarray(f[:n], float), np.asarray(h[:n], float))
    g = canon.gyro_from_sao(sao, default=float("nan"))
    t = sao.get("datetime")
    prof = None
    if len(sao.get("profile_h", [])) and len(sao.get("profile_fp", [])):
        n = min(len(sao["profile_h"]), len(sao["profile_fp"]))
        prof = (np.asarray(sao["profile_fp"][:n], float), np.asarray(sao["profile_h"][:n], float))
    return ref, traces, (g if np.isfinite(g) else None), (t.isoformat() if t else None), prof


def digi_points(df) -> dict:
    """Эхо RSF/SBF для рисунка: порог как в read_canon (медиана положительных амплитуд поляризации + 6 дБ)."""
    pol = (df.pol.values == "X").astype(int)
    keep = np.isin(df.pol.values, ("O", "X"))
    v = np.zeros(len(df))
    for p_ in (0, 1):
        k = keep & (pol == p_)
        a = df.amp_db.values[k]
        thr = np.median(a[a > 0]) + 6.0 if (a > 0).any() else 0.0
        v[k] = np.clip(a - thr, 0, 24) / 24
    k = keep & (v > 0)
    return {"pol": pol[k], "f": df.freq_mhz.values[k], "h": df.height_km.values[k], "v": v[k]}


def digisonde(item: Item, sao: Item | None, points: bool = True) -> Sounding:
    p = _tmp(item.data, "." + item.kind.upper())
    try:
        x = dfm.read_canon(p)
        try:
            points = digi_points(dfm.read_ionogram(p)[1]) if points else None
        except Exception:
            points = None
    finally:
        p.unlink(missing_ok=True)
    pf = dfm.parse_header(item.data[:dfm.HEADER_LEN])
    m = DIGI_NAME.search(item.name)
    code = m.group(1) if m else None
    if m:
        y, doy, hh, mi, ss = map(int, m.groups()[1:])
        t = (datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mi, seconds=ss)).isoformat()
    else:
        t = pf.date.isoformat()
    st = station_info(code)
    s = Sounding(x=x, source=item.kind.upper(), name=item.name, station=code, station_name=st.get("name"),
                 time=t, lat=st.get("lat"), lon=st.get("lon"), files=[item.name], points=points)
    if st.get("gyro"):
        s.gyro, s.gyro_src = st["gyro"], f"станция {code} (медиана SAO корпуса)"
    if sao is not None:
        ref, traces, g, _t, prof = sao_reference(sao.data)
        s.reference, s.reference_name, s.ref_traces, s.ref_profile = ref, "ARTIST (SAO)", traces, prof
        s.files.append(sao.name)
        if g:
            s.gyro, s.gyro_src = g, "SAO, группа 1"
    if not x.any():
        s.notes.append("в файле нет эха в окне 1–15 МГц × 80–720 км")
    return s


def parus_sounding(items: dict[str, Item]) -> Sounding:
    b = items["parus_bin"]
    ion = parus.parse_bin(b.data)
    notes = []
    if ion.consumed != ion.size:
        notes.append(f"разбор «Паруса» остановился на байте {ion.consumed} из {ion.size}")
    meta = parus.parse_passport(items["parus_passport"].data.decode("utf-8", "replace")) if "parus_passport" in items else {}
    ion.meta = meta
    if not meta:
        notes.append("нет паспорта <id>.csv: шаг по высоте принят 1,5 км, время и станция неизвестны")
    code = str(meta.get("station_id") or "") or None
    st = station_info(code)
    s = Sounding(x=parus.to_canon(ion), source="ПАРУС", name=b.name, station=code, points=parus.points(ion),
                 station_name=st.get("name"), time=(meta.get("time_sound") or "").replace(" ", "T") or None,
                 lat=meta.get("latitude") or st.get("lat"), lon=meta.get("longitude") or st.get("lon"),
                 notes=notes, files=[i.name for i in items.values()])
    if st.get("gyro"):
        s.gyro, s.gyro_src = st["gyro"], f"станция {st.get('ursi', code)} (медиана SAO корпуса)"
    if "parus_scaled" in items:
        s.reference = parus.parse_scaled(items["parus_scaled"].data.decode("utf-8", "replace"))
        s.reference_name = "Парус-А (автоскейлинг ИПГ)"
    for k, it in items.items():
        if k.startswith("parus_trace:"):
            layer = k.split(":", 1)[1]
            s.ref_traces[layer] = parus.parse_trace(it.data)
    return s


def soundings(files: list[tuple[str, bytes]]) -> tuple[list[Sounding], list[str]]:
    """Все файлы запроса → сеансы для конвейера + сообщения о том, что пропущено."""
    items = expand(files)
    groups: dict[str, dict[str, Item]] = {}
    skipped = []
    for it in items:
        key = it.kind
        if it.kind == "parus_trace":
            m = re.search(r"_trace_([A-Za-z0-9]+)\.bin$", it.name)
            layer = m.group(1) if m else "?"
            key = f"parus_trace:{layer[:-1] if layer[-1] in 'ox' else layer}{'' if layer.endswith('o') else 'x'}"
        groups.setdefault(it.stem, {})[key] = it
    out = []
    for stem, g in groups.items():
        try:
            if "rsf" in g or "sbf" in g:
                out.append(digisonde(g.get("rsf") or g["sbf"], g.get("sao")))
            elif "parus_bin" in g:
                out.append(parus_sounding(g))
            elif any(k in g for k in ("png", "jpeg", "gif")):
                it = g.get("png") or g.get("jpeg") or g["gif"]
                s = picture.load(it.name, it.data)
                if "sao" in g:
                    ref, traces, gy, _, prof = sao_reference(g["sao"].data)
                    s.reference, s.reference_name, s.ref_traces, s.ref_profile = ref, "ARTIST (SAO)", traces, prof
                    s.files.append(g["sao"].name)
                    if gy:
                        s.gyro, s.gyro_src = gy, "SAO, группа 1"
                elif "parus_scaled" in g:                   # картинка ИПГ + разметка «Паруса» того же сеанса
                    s.reference = parus.parse_scaled(g["parus_scaled"].data.decode("utf-8", "replace"))
                    s.reference_name = "Парус-А (автоскейлинг ИПГ)"
                    s.files.append(g["parus_scaled"].name)
                    for k, tr in sorted(g.items()):
                        if k.startswith("parus_trace:"):
                            s.ref_traces[k.split(":", 1)[1]] = parus.parse_trace(tr.data)
                            s.files.append(tr.name)
                out.append(s)
            elif "mmm" in g or "16c" in g:
                skipped.append(f"{stem}: формат {'MMM' if 'mmm' in g else '16C'} (Digisonde-256) распознан, "
                               "разбор пока не реализован — пришлите RSF/SBF или картинку")
            elif "dft" in g:
                skipped.append(f"{stem}: DFT — данные дрейфа Digisonde, а не ионограмма")
            elif "sao" in g:
                skipped.append(f"{stem}: только SAO — это разметка ARTIST без сырых данных; пришлите вместе с RSF/SBF")
            else:
                skipped.append(f"{stem}: не распознано ({', '.join(sorted(i.name for i in g.values()))})")
        except picture.Unsupported as e:
            skipped.append(f"{stem}: {e}")
        except Exception as e:     # один плохой файл не роняет пакет
            skipped.append(f"{stem}: ошибка разбора — {type(e).__name__}: {e}")
    return out, skipped
