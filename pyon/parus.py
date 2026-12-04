"""parus.py — сырые ионограммы «Парус-А» (ИПГ / ИЗМИРАН): .bin + паспорт .csv → растр; разметка «Паруса»
(псевдо-SAO из следов для масок `canon.masks_from_sao`, профиль из `_sc.csv`) — research/09-finetune.md §2, §4;
формат — service/docs/01-data.md §3.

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


# ----------------------------------------------------------------------------- разметка «Паруса» → метки E7
TRACE_LAYERS = {"F2o": "F2o", "F1o": "F1o", "Eo": "Eo"}       # след «Паруса» → ключ SAO (canon.TRACE_KEYS)
DF_INTERP = 0.02                                               # МГц: шаг интерполяции редких точек следа


def densify(f: np.ndarray, h: np.ndarray, step: float = DF_INTERP) -> tuple[np.ndarray, np.ndarray]:
    """Редкие точки следа (у «Паруса» — через 0,1–0,3 МГц) → полилиния с шагом step по частоте
    (линейная интерполяция h′; без неё маска на решётке 0,11 МГц выходит пунктирной)."""
    ok = np.isfinite(f) & np.isfinite(h)
    f, h = f[ok], h[ok]
    if len(f) < 2:
        return f, h
    o = np.argsort(f, kind="stable")
    f, h = f[o], h[o]
    grid = np.arange(f[0], f[-1] + 1e-9, step)
    return grid, np.interp(grid, f, h)


def profile_from_sc(text: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Поле `profile` `_sc.csv` (литерал bytes: пары float32 «fp МГц, h км», шаг 5 км) → (fp, h)."""
    import ast
    row = next(csv.DictReader(io.StringIO(text)))
    raw = row.get("profile") or ""
    if not raw.startswith("b"):
        return None
    try:
        v = np.frombuffer(ast.literal_eval(raw), "<f4").reshape(-1, 2).astype(float)
    except (ValueError, SyntaxError):
        return None
    return (v[:, 0], v[:, 1]) if len(v) >= 3 else None


def pseudo_sao(traces: dict[str, tuple[np.ndarray, np.ndarray]], sc: dict | None = None,
               profile: tuple | None = None) -> dict:
    """Разметка «Паруса» в виде словаря SAO: следы O (F2, F1, E — уплотнённые), Es — полоса на h′Es
    от fbEs (иначе fmin) до foEs, профиль — profile_h/profile_fp, hmF2 — в scaled."""
    sao = {}
    for layer, key in TRACE_LAYERS.items():
        if layer in traces and len(traces[layer][0]) >= 1:
            f, h = densify(*traces[layer]) if len(traces[layer][0]) >= 2 else traces[layer]
            sao[f"{key}_freq"], sao[f"{key}_vh"] = f, h
    sc = sc or {}
    fo, hv = sc.get("foEs", np.nan), sc.get("hEs", np.nan)
    lo = sc.get("fbEs", np.nan)
    lo = lo if np.isfinite(lo) else sc.get("fmin", np.nan)
    if np.isfinite(fo) and np.isfinite(hv):
        lo = lo if np.isfinite(lo) and lo < fo else max(1.0, fo - 1.0)
        f = np.arange(lo, fo + 1e-9, DF_INTERP)
        sao["Es_freq"], sao["Es_vh"] = f, np.full(len(f), hv)
    if profile is not None:
        sao["profile_fp"], sao["profile_h"] = profile
    import pandas as pd
    sao["scaled"] = pd.Series({"hmF2": sc.get("hmF2", np.nan), "foF2": sc.get("foF2", np.nan)})
    return sao


class ZipIndex:
    """Опись членов zip без объектов ZipInfo (≈ 400 байт на член, у каждого воркера — своя копия): имена —
    отсортированный массив bytes, смещение, размеры и метод сжатия — int64 (≈ 60 байт на член). Строится в
    родительском процессе; воркеры DataLoader получают её через fork без копирования страниц — у элементов numpy
    нет счётчиков ссылок (инцидент 2026-12-04: рост памяти воркеров E7, research/09-finetune.md §7)."""

    def __init__(self, path):
        import zipfile
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = np.array([i.filename.encode("utf-8") for i in infos])
            meta = np.array([(i.header_offset, i.compress_size, i.file_size, i.compress_type) for i in infos], np.int64)
        order = np.argsort(names, kind="stable")
        self.path, self.names, self.meta = str(path), names[order], meta[order]

    def read(self, fd: int, member: str) -> bytes | None:
        """Член по имени: os.pread не трогает смещение файла — дескриптор можно делить между процессами."""
        import os
        import zlib
        key = member.encode("utf-8")
        k = int(np.searchsorted(self.names, key))
        if k >= len(self.names) or self.names[k] != key:
            return None
        off, csize, _usize, method = (int(v) for v in self.meta[k])
        h = os.pread(fd, 30, off)
        if h[:4] != b"PK\x03\x04":
            raise ValueError(f"{self.path}: нет локального заголовка {member}")
        n, e = struct.unpack("<HH", h[26:30])
        data = os.pread(fd, csize, off + 30 + n + e)
        if method == 0:
            return data
        if method == 8:
            return zlib.decompress(data, -15)
        raise ValueError(f"{self.path}: метод сжатия {method} не поддержан ({member})")


_INDEX: dict = {}                              # путь zip → ZipIndex (общая на процесс, наследуется воркерами)


class ZipReader:
    """Чтение сеанса «Паруса» прямо из годового zip (без распаковки на диск). Описи zip — общие (ZipIndex,
    `preload` в родительском процессе до запуска воркеров); дескрипторы файлов открываются по требованию."""

    def __init__(self, root):
        from pathlib import Path
        self.root, self._fd = Path(root), {}

    def index(self, zipname: str) -> ZipIndex:
        key = str(self.root / zipname)
        ix = _INDEX.get(key)
        if ix is None:
            ix = _INDEX[key] = ZipIndex(key)
        return ix

    def preload(self, zipnames) -> "ZipReader":
        for zn in sorted({str(z) for z in zipnames}):
            self.index(zn)
        return self

    def read(self, zipname: str, member: str) -> bytes | None:
        import os
        fd = self._fd.get(zipname)
        if fd is None:
            fd = self._fd[zipname] = os.open(self.root / zipname, os.O_RDONLY)
        return self.index(zipname).read(fd, member)

    def session(self, zipname: str, sid: str, traces: str = "") -> dict:
        """→ {bin, passport, scaled (текст), traces: {слой: (f, h)}} для сеанса sid."""
        year = zipname.split(".")[0]
        out = {"bin": self.read(zipname, f"{year}/{sid}.bin"),
               "passport": self.read(zipname, f"{year}/{sid}.csv"),
               "scaled": self.read(zipname, f"{year}/{sid}_sc.csv"), "traces": {}}
        for t in [x for x in (traces or "").split("|") if x]:
            b = self.read(zipname, f"{year}/{sid}_trace_{t}.bin")
            if b:
                out["traces"][t] = parse_trace(b)
        return out
