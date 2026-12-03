"""parus.py — сырые ионограммы «Парус-А» (ИПГ / ИЗМИРАН): .bin + паспорт .csv → растр; разметка «Паруса».

Формат восстановлен по данным хранилища ionogram (parus/<год>.zip, 2005–2025): спецификации ИПГ
у нас нет, в документации хранилища (Digisonde/raznoe/!documentation) формата «Паруса» тоже нет.
Проверки восстановления (docs/01-data.md): разбор доходит ровно до конца файла; эхо совпадает со
следами автоскейлинга «Паруса» (_trace_*.bin).

Запись частоты — 13 байт + блоки эха, little-endian:
  u16 f, кГц | u16 (=8) | u16 (=20) | u8 (=100) | u8 (=10) | u8 (=0) | u8 g | u8 g | u8 nO | u8 nX |
  nO + nX блоков: u32 h0, м | u16 n | n × u8 амплитуда   (сначала nO блоков O, затем nX блоков X);
  nO = nX = 255 — метка «частота не принята», блоков нет.
Отсчёт k блока — высота h0 + k·height_step (шаг — из паспорта, м). Хранится только эхо (шума нет).
Паспорт <id>.csv: iono_key, time_sound, station_id, latitude, longitude, …, height_min/max/step (м),
freq_min/max (кГц), count_freq. Разметка: <id>_sc.csv (характеристики + флаги), <id>_trace_<сл><o|x>.bin
(float32 пары f МГц, h′ км).

Растр — та же каноническая решётка и шкала, что у RSF (pyon.canon, pyon.digi_formats.read_canon):
uint8 [2 (O, X), 128 (h′ 80–720 км), 128 (f 1–15 МГц)], значение = clip(A − OFFSET_DB, 0, 24) · 255/24,
где A — амплитуда «Паруса». Гипотеза «A — превышение над шумом в дБ, смещение 6 как у RSF» опровергнута
(медиана |ΔfoF2| против разметки «Паруса» 0,68 МГц, 55 % грубых); смещение 24 подобрано на 2012–2018 гг.
(0,122 МГц) и проверено на 2019–2025 гг. (0,137 МГц) — docs/03-benchmarks.md §2. 2018–2019 гг. — иной режим
амплитуд (грубых 63–79 %), нормировка по сеансу — следующий шаг.
"""
from __future__ import annotations

import csv
import io
import struct
from dataclasses import dataclass, field

import numpy as np

from pyon import canon

REC = struct.Struct("<HHHBBBBBBB")
BLK = struct.Struct("<IH")
OFFSET_DB = 24.0         # подбор по разметке «Паруса»: docs/03-benchmarks.md §2 (гипотеза 6 дБ опровергнута)
SPAN_DB = 24.0


@dataclass
class ParusIonogram:
    freqs_khz: np.ndarray                    # [nrec]
    echoes: list = field(default_factory=list)   # (pol 0/1, f_kHz, h0_m, амплитуды uint8)
    meta: dict = field(default_factory=dict)
    consumed: int = 0
    size: int = 0


def is_parus_bin(data: bytes) -> bool:
    """Сигнатура: первая запись — частота 0,5–30 МГц и служебные поля (…, 100, 10, 0); второе поле
    (код антенны: 0, 4, 8) и байты g меняются от сеанса. Решает пробный разбор: он обязан дойти ровно
    до конца файла."""
    if len(data) < REC.size:
        return False
    f, a, b, c, d, e, g1, g2, no, nx = REC.unpack_from(data, 0)
    if not (500 <= f <= 30000 and (c, d, e) == (100, 10, 0)):
        return False
    try:
        return parse_bin(data).consumed == len(data)
    except (struct.error, ValueError):
        return False


def parse_bin(data: bytes) -> ParusIonogram:
    pos, freqs, echoes = 0, [], []
    n = len(data)
    while pos + REC.size <= n:
        f, _a, _b, _c, _d, _e, _g1, _g2, no, nx = REC.unpack_from(data, pos)
        pos += REC.size
        freqs.append(f)
        if no == 255 and nx == 255:          # метка «частота не принята»: блоков за записью нет
            continue
        for k in range(no + nx):
            h0, cnt = BLK.unpack_from(data, pos)
            pos += BLK.size
            echoes.append((0 if k < no else 1, f, h0, np.frombuffer(data, np.uint8, cnt, pos)))
            pos += cnt
    return ParusIonogram(np.asarray(freqs), echoes, {}, pos, n)


def parse_passport(text: str) -> dict:
    row = next(csv.DictReader(io.StringIO(text)))
    out = dict(row)
    for k in ("latitude", "longitude"):
        out[k] = float(row[k]) if row.get(k) else float("nan")
    for k in ("height_min", "height_max", "height_step", "freq_min", "freq_max", "count_freq", "repeat_period"):
        out[k] = int(float(row[k])) if row.get(k) else None
    return out


def to_canon(ion: ParusIonogram, height_step_m: float | None = None, offset_db: float = OFFSET_DB) -> np.ndarray:
    """Эхо → каноническая матрица uint8 [2, NH, NF] (max по ячейке, как в read_canon)."""
    step = float(height_step_m or ion.meta.get("height_step") or 1500)
    out = np.zeros((2, canon.NH, canon.NF), np.float32)
    for pol, f_khz, h0, amps in ion.echoes:
        jf = int(round((f_khz / 1000.0 - canon.F_MIN) / (canon.F_MAX - canon.F_MIN) * (canon.NF - 1)))
        if not 0 <= jf < canon.NF:
            continue
        h = (h0 + step * np.arange(len(amps))) / 1000.0
        ok = (h >= canon.H_MIN) & (h <= canon.H_MAX)
        if not ok.any():
            continue
        jh = np.round((h[ok] - canon.H_MIN) / (canon.H_MAX - canon.H_MIN) * (canon.NH - 1)).astype(int)
        v = np.clip(amps[ok].astype(np.float32) - offset_db, 0, SPAN_DB)
        np.maximum.at(out[pol], (jh, np.full_like(jh, jf)), v)
    return (out * np.float32(255.0 / SPAN_DB)).astype(np.uint8)


def points(ion: ParusIonogram) -> dict:
    """Эхо в исходном разрешении для рисунка (сила — в той же шкале, что растр, нормированная на 1)."""
    step = float(ion.meta.get("height_step") or 1500)
    P = {"pol": [], "f": [], "h": [], "v": []}
    for pol, f_khz, h0, amps in ion.echoes:
        n = len(amps)
        P["pol"].append(np.full(n, pol)); P["f"].append(np.full(n, f_khz / 1000.0))
        P["h"].append((h0 + step * np.arange(n)) / 1000.0)
        P["v"].append(np.clip(amps.astype(float) - OFFSET_DB, 0, SPAN_DB) / SPAN_DB)
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in P.items()}
    keep = out["v"] > 0
    return {k: v[keep] for k, v in out.items()}


SC_MAP = {"foF2": "foF2", "foF1": "foF1", "foE": "foE", "foEs": "foEs", "fmin": "fmin", "fxI": "fxI",
          "hF": "hvF", "hF2": "hvF2", "hE": "hvE", "hEs": "hvEs", "hmF2": "hmF2", "hmF1": "hmF1", "hmE": "hmE",
          "MUF3000": "MUF3000F2", "fbEs": "fbEs", "fxF2": "fxF2", "hpF2": "hpF2"}


def parse_scaled(text: str) -> dict:
    """<id>_sc.csv → характеристики «Паруса» (наши имена; nan, если не измерено) + флаги качества."""
    row = next(csv.DictReader(io.StringIO(text)))
    out, flags = {}, {}
    for ours, theirs in SC_MAP.items():
        try:
            out[ours] = float(row.get(theirs, "nan") or "nan")
        except ValueError:
            out[ours] = float("nan")
        q = (row.get(theirs + "_q") or "").strip()
        if q:
            flags[ours] = q
    if np.isfinite(out.get("MUF3000", np.nan)) and np.isfinite(out.get("foF2", np.nan)) and out["foF2"] > 0:
        out["M3000F2"] = out["MUF3000"] / out["foF2"]
    out["_flags"] = flags
    out["_spreadF"] = (row.get("type_SpreadF") or "").strip()
    out["_typeEs"] = (row.get("type_Es") or "").strip()
    return out


def parse_trace(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    v = np.frombuffer(data[: len(data) // 8 * 8], "<f4").reshape(-1, 2)
    return v[:, 0].astype(float), v[:, 1].astype(float)
