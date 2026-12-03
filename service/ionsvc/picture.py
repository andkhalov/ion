"""picture.py — картинка ионограммы → каноническая матрица (обратная растеризация).

Макеты (docs/01-data.md §Картинки):
  * ИПГ («Парус-А», ipg.geospace.ru; хранилище ipg-pics-ig): 800×600, рамка графика x 51…653,
    y 30…556; частота 0–14 МГц (43 пкс/МГц), действующая высота 0–850 км (526 пкс / 850 км);
    O — красная шкала из 10 ступеней, X — зелёная из 11; темнее = сильнее. Ступень → амплитуда
    «Паруса» по калибровке на сырых данных того же сеанса (2025-01-01 00:00, 34502: 6 тыс. пикселей),
    далее та же шкала, что у ionsvc.parus.to_canon;
  * Lowell (Ion2Png у NOAA, DIDBase-портал у GIRO) — ionsvc.lowell (оси читаются с картинки).
"""
from __future__ import annotations

import io
import re
from datetime import datetime

import numpy as np
from PIL import Image

from ionsvc import parus
from pyon import canon


class Unsupported(ValueError):
    pass


IPG = dict(x0=51, x1=653, y0=556, y1=30, f0=0.0, f1=14.0, h0=0.0, h1=850.0)
# медиана амплитуды «Паруса» по ступени цвета (калибровка 2025-01-01 00:00, станция 34502)
AMP_O = np.array([47, 46, 41, 36, 32, 26, 21, 18, 12, 9], float)
AMP_X = np.array([54.5, 49, 45, 41, 36, 32, 26, 22, 18, 13, 9], float)
IPG_NAME = re.compile(r"(\d{5})-(\d{14})")


def _is_ipg(im: np.ndarray) -> bool:
    if im.shape[:2] != (600, 800):
        return False
    dark = im.sum(2) < 200
    return dark[30:557, 51].mean() > 0.9 and dark[30:557, 653].mean() > 0.9 and dark[30, 51:654].mean() > 0.9


def _canon_from_points(pol, f_mhz, h_km, amp) -> np.ndarray:
    out = np.zeros((2, canon.NH, canon.NF), np.float32)
    jf = np.round((f_mhz - canon.F_MIN) / (canon.F_MAX - canon.F_MIN) * (canon.NF - 1)).astype(int)
    jh = np.round((h_km - canon.H_MIN) / (canon.H_MAX - canon.H_MIN) * (canon.NH - 1)).astype(int)
    ok = (jf >= 0) & (jf < canon.NF) & (jh >= 0) & (jh < canon.NH)
    v = np.clip(amp - parus.OFFSET_DB, 0, parus.SPAN_DB)
    np.maximum.at(out, (pol[ok], jh[ok], jf[ok]), v[ok])
    return (out * np.float32(255.0 / parus.SPAN_DB)).astype(np.uint8)


def decode_ipg(im: np.ndarray) -> np.ndarray:
    L = IPG
    sub = im[L["y1"] + 1:L["y0"], L["x0"] + 1:L["x1"]].astype(int)
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    red = (r > g + 40) & (r > b + 40)
    green = (g > r + 30) & (g > b + 30)
    pols, fs, hs, amps = [], [], [], []
    for pol, mask, ch, base, table in ((0, red, 1, 34, AMP_O), (1, green, 0, 17, AMP_X)):
        ys, xs = np.nonzero(mask)
        lev = np.clip(np.round((sub[ys, xs, ch] - base) / 17).astype(int), 0, len(table) - 1)
        x = xs + L["x0"] + 1
        y = ys + L["y1"] + 1
        fs.append(L["f0"] + (x - L["x0"]) / (L["x1"] - L["x0"]) * (L["f1"] - L["f0"]))
        hs.append(L["h0"] + (L["y0"] - y) / (L["y0"] - L["y1"]) * (L["h1"] - L["h0"]))
        amps.append(table[lev])
        pols.append(np.full(len(xs), pol))
    P = {"pol": np.concatenate(pols), "f": np.concatenate(fs), "h": np.concatenate(hs), "a": np.concatenate(amps)}
    x = _canon_from_points(P["pol"], P["f"], P["h"], P["a"])
    pts = {"pol": P["pol"], "f": P["f"], "h": P["h"],
           "v": np.clip(P["a"] - parus.OFFSET_DB, 0, parus.SPAN_DB) / parus.SPAN_DB}
    return x, pts


def load(name: str, data: bytes):
    from ionsvc.formats import station_info
    from ionsvc.pipeline import Sounding
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise Unsupported(f"картинка не открывается: {e}") from e
    im = np.asarray(img.convert("RGB"))
    if _is_ipg(im):
        x, pts = decode_ipg(im)
        m = IPG_NAME.search(name)
        code = m.group(1) if m else None
        t = datetime.strptime(m.group(2), "%Y%m%d%H%M%S").isoformat() if m else None
        st = station_info(code)
        s = Sounding(x=x, source="КАРТИНКА-ИПГ", name=name, station=code, station_name=st.get("name"), time=t,
                     lat=st.get("lat"), lon=st.get("lon"), files=[name], points=pts)
        if st.get("gyro"):
            s.gyro, s.gyro_src = st["gyro"], f"станция {st.get('ursi', code)} (медиана SAO корпуса)"
        if not m:
            s.notes.append("станция и время не определены: имя файла не вида <станция>-ГГГГММДДччммсс.png")
        s.notes.append("вход восстановлен с картинки ИПГ: 10–11 ступеней цвета вместо амплитуд, разрешение 0,023 МГц × 1,6 км")
        s.notes.append("точность по картинке ИПГ: медиана |ΔfoF2| 0,15 МГц, грубых 31 % против разметки «Паруса» "
                       "(бенчмарк 2020–2025; у RSF 2 %)")
        return s
    from ionsvc import lowell
    if lowell.is_lowell(im):
        return lowell.load(name, im)
    raise Unsupported(f"макет картинки {im.shape[1]}×{im.shape[0]} не распознан: поддерживаются картинки "
                      "ИПГ («Парус-А») и Lowell (Ion2Png, GIRO DIDBase)")
