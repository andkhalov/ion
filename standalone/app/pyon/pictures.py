# -*- coding: utf-8 -*-
"""
pictures.py — картинки ионограмм → каноническая матрица (обратная растеризация): research/09-finetune.md §4,
service/docs/01-data.md §4 (макеты), service/docs/03-benchmarks.md §2.2 (яркость эха).

Макеты:
  ipg     ИПГ («Парус-А»), 800×600: оси фиксированы (0–14 МГц × 0–850 км, рамка x 51…653, y 30…556);
          O — красная шкала из 10 ступеней, X — зелёная из 11; ступень → амплитуда «Паруса» (калибровка на
          сырье того же сеанса) → та же шкала, что pyon.parus.to_canon.
  lowell  Ion2Png (NOAA, 700×600) и портал GIRO DIDBase (900×600): оси читаются по шаблонам цифр;
          X− и X+ (зелёные) → X, прочие насыщенные цвета → O; эхо одной яркости (амплитуды нет).
  dias    DIAS (550×420): оси — по шаблонам цифр DIAS; легенда: Xq−, Xq+, Xo+, Xo− (жёлтые и зелёные) → X,
          O±1…4 и Q± → O; эхо одной яркости.
Шкалы осей кэшируются в процессе по отпечатку области подписей: у одной программы зондирования подписи
одинаковы (в выборке DB049 2016 — две программы), поэтому распознавание цифр идёт один раз на программу.

API: detect(im) → 'ipg' | 'lowell' | 'dias' | None;
     decode(im, layout=None, echo_value=ECHO_VALUE) → (x uint8 [2, NH, NF], points, meta)
     build_templates(layout, samples) — шаблоны цифр по картинкам с известными подписями (pyon/data/).
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from pyon import canon
from pyon import parus

DATA = Path(__file__).resolve().parent / "data"
GLYPH = (14, 10)
ECHO_VALUE = 50                     # uint8 ≈ 4,7 дБ над порогом: подбор на Ion2Png, проверка на GIRO
IPG = dict(x0=51, x1=653, y0=556, y1=30, f0=0.0, f1=14.0, h0=0.0, h1=850.0)
AMP_O = np.array([47, 46, 41, 36, 32, 26, 21, 18, 12, 9], float)
AMP_X = np.array([54.5, 49, 45, 41, 36, 32, 26, 22, 18, 13, 9], float)
LOWELL_X = np.array([(0, 130, 0), (0, 128, 0), (132, 186, 99), (129, 184, 96)])
DIAS_X = np.array([(255, 255, 73), (255, 205, 0), (173, 255, 173), (0, 173, 0)])      # Xq−, Xq+, Xo+, Xo−
# области подписей относительно рамки (t, b, l, r): частота — строки под рамкой; высота — столбцы слева
REGIONS = {"lowell": dict(fx=(7, 26, -20, 20), hx=(-48, -8), gap_label=5, gap_h=4),
           "dias": dict(fx=(3, 20, -12, 12), hx=(-35, -5), gap_label=4, gap_h=8)}   # засечки DIAS — в 1–3 пкс от рамки
_AXES_CACHE: dict = {}


# ----------------------------------------------------------------------------- общие части
def _dark(im: np.ndarray, thr: int = 300) -> np.ndarray:
    return im.sum(2, dtype=np.uint16) < thr


def frame(im: np.ndarray):
    """(top, bottom, left, right) рамки — самые длинные тёмные линии; None, если рамки нет."""
    d = _dark(im, 60)
    H, W = d.shape
    rows = np.flatnonzero(d.sum(1) > 0.5 * W)
    cols = np.flatnonzero(d.sum(0) > 0.5 * H)
    if len(rows) < 2 or len(cols) < 2:
        return None
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def _segments(mask: np.ndarray, min_gap: int = 2):
    cols = mask.any(0)
    segs, x, W = [], 0, len(cols)
    while x < W:
        if not cols[x]:
            x += 1
            continue
        s, gap = x, 0
        while x < W and gap < min_gap:
            gap = gap + 1 if not cols[x] else 0
            x += 1
        segs.append((s, x - gap))
    return segs


def _split_glyphs(sub: np.ndarray):
    """Цифры подписи: разрез по пустому столбцу; узкий осколок ≤ 2 пкс в 1 столбце от соседа — к нему."""
    out = []
    for s, e in _segments(sub, 1):
        if out and (out[-1][1] - out[-1][0] <= 2) and s - out[-1][1] <= 1 and e - out[-1][0] <= 8:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _norm(g: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(g)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H, W = GLYPH
    return g[np.ix_((np.arange(H) * g.shape[0] / H).astype(int), (np.arange(W) * g.shape[1] / W).astype(int))].astype(np.float32)


def _labels(d: np.ndarray, y0: int, y1: int, x0: int, x1: int, min_gap_label: int = 5):
    box = d[y0:y1, x0:x1]
    out = []
    for s, e in _segments(box, min_gap_label):
        sub = box[:, s:e]
        rows = np.nonzero(sub.any(1))[0]
        if not len(rows):
            continue
        glyphs = [sub[rows.min():rows.max() + 1, a:b] for a, b in _split_glyphs(sub)]
        glyphs = [g for g in glyphs if g.sum() >= 4]
        if glyphs:
            out.append(((x0 + s + x0 + e) / 2, y0 + (rows.min() + rows.max()) / 2, glyphs))
    return out


@lru_cache(maxsize=None)
def _tpl(layout: str):
    p = DATA / f"digits_{layout}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["T"], z["D"]


def _read(glyphs, tpl) -> int | None:
    if tpl is None or not glyphs:
        return None
    T, D = tpl
    s = ""
    for g in glyphs:
        if g.shape[1] > 2.2 * g.shape[0]:
            return None
        sc = (T == _norm(g)[None]).mean((1, 2))
        k = int(np.argmax(sc))
        if sc[k] < 0.75:
            return None
        s += str(int(D[k]))
    return int(s) if s else None


def _fit(pairs):
    """Линейная шкала по парам (пиксель, значение) с отбраковкой выбросов → (a, b, невязка, n)."""
    p = np.array(pairs, float)
    if len(p) < 3:
        return None
    keep = np.ones(len(p), bool)
    for _ in range(3):
        A = np.c_[p[:, 0], np.ones(len(p))]
        (a, b), *_ = np.linalg.lstsq(A, p[:, 1], rcond=None)
        res = np.abs(A @ [a, b] - p[:, 1])
        tol = max(3 * np.median(res), 0.02 * (p[:, 1].max() - p[:, 1].min()))
        keep = res <= tol
        if keep.all() or keep.sum() < 3:
            break
        p = p[keep]
    return float(a), float(b), float(np.max(res[keep]) if keep.any() else np.inf), int(len(p))


def _height_labels(d, t, b, x0, x1, tpl, gap):
    out, rows = [], d[max(0, t - 8):b + 9, x0:x1].any(1)
    y, H, off = 0, len(rows), max(0, t - 8)
    while y < H:
        if not rows[y]:
            y += 1
            continue
        s = y
        while y < H and rows[y]:
            y += 1
        if y - s >= 5:
            for _, cy, g in _labels(d, off + s, off + y, x0, x1, gap):
                v = _read(g, tpl)
                if v is not None:
                    out.append((cy, v))
    return out


def _label_boxes(layout: str, fr, shape):
    t, b, l, r = fr
    R = REGIONS[layout]
    y0, y1, dx0, dx1 = R["fx"]
    fbox = (b + y0, min(b + y1, shape[0]), max(0, l + dx0), min(shape[1], r + dx1))
    hx = R["hx"]
    hbox = (max(0, l + hx[0]), l + hx[1]) if hx else (0, max(1, l - 3))
    return fbox, hbox


def axes(im: np.ndarray, layout: str, fr=None):
    """Шкалы f(x) = a·x + b (МГц) и h(y) (км) по подписям; кэш по отпечатку области подписей.
    Тёмные пиксели считаются только в областях подписей (не по всей картинке)."""
    fr = fr or frame(im)
    if fr is None:
        return None, None, None, {"freq_labels": [], "height_labels": []}
    t, b, l, r = fr
    fbox, hbox = _label_boxes(layout, fr, im.shape)
    d = np.zeros(im.shape[:2], bool)
    d[fbox[0]:fbox[1], fbox[2]:fbox[3]] = _dark(im[fbox[0]:fbox[1], fbox[2]:fbox[3]], 300)
    y0 = max(0, t - 8)
    d[y0:b + 9, hbox[0]:hbox[1]] = _dark(im[y0:b + 9, hbox[0]:hbox[1]], 300)
    key = (layout, im.shape, fr, hashlib.md5(d[fbox[0]:fbox[1], fbox[2]:fbox[3]].tobytes()
                                             + d[t:b, hbox[0]:hbox[1]].tobytes()).hexdigest())
    hit = _AXES_CACHE.get(key)
    if hit is not None:
        return fr, hit[0], hit[1], hit[2]
    tpl = _tpl(layout)
    R = REGIONS[layout]
    fx = [(cx, v) for cx, _, g in _labels(d, fbox[0], fbox[1], fbox[2], fbox[3], R["gap_label"])
          if (v := _read(g, tpl)) is not None and v < 40]
    yl = _height_labels(d, t, b, hbox[0], hbox[1], tpl, R["gap_h"])
    f, h = _fit(fx), _fit(yl)
    info = {"freq_labels": fx, "height_labels": yl}
    if f is not None and h is not None and len(_AXES_CACHE) < 4096:
        _AXES_CACHE[key] = (f, h, info)
    return fr, f, h, info


# ----------------------------------------------------------------------------- макеты
def _is_ipg(im) -> bool:
    if im.shape[:2] != (600, 800):
        return False
    dark = im.astype(np.int16).sum(2) < 200
    return dark[30:557, 51].mean() > 0.9 and dark[30:557, 653].mean() > 0.9 and dark[30, 51:654].mean() > 0.9


def _has_colors(region: np.ndarray, palette: np.ndarray, min_px: int = 40, tol: int = 12) -> int:
    reg = region.astype(np.int16)
    return sum(int((np.abs(reg - c).sum(2) < tol).sum() > min_px) for c in palette)


def detect(im: np.ndarray, with_frame: bool = False):
    """Макет картинки; with_frame=True → (макет, рамка), чтобы не искать рамку дважды."""
    if _is_ipg(im):
        return ("ipg", None) if with_frame else "ipg"
    fr = frame(im)
    lay = None
    if fr is not None:
        t, b, l, r = fr
        right = im[t:b, r + 2:]
        below = im[b + 25:min(im.shape[0], b + 55)]
        if right.size and _has_colors(right, LOWELL_X) >= 2:
            lay = "lowell"
        elif below.size and _has_colors(below, DIAS_X) >= 3:
            lay = "dias"
    return (lay, fr) if with_frame else lay


def _raster(pol, f, h, value) -> np.ndarray:
    out = np.zeros((2, canon.NH, canon.NF), np.uint8)
    jf = np.round((f - canon.F_MIN) / (canon.F_MAX - canon.F_MIN) * (canon.NF - 1)).astype(int)
    jh = np.round((h - canon.H_MIN) / (canon.H_MAX - canon.H_MIN) * (canon.NH - 1)).astype(int)
    ok = (jf >= 0) & (jf < canon.NF) & (jh >= 0) & (jh < canon.NH)
    if np.ndim(value) == 0:
        out[pol[ok], jh[ok], jf[ok]] = value
    else:
        v = np.asarray(value)[ok]
        np.maximum.at(out, (pol[ok], jh[ok], jf[ok]), v.astype(np.uint8))
    return out


def decode_ipg(im: np.ndarray, offset_db: float | None = None):
    L = IPG
    sub = im[L["y1"] + 1:L["y0"], L["x0"] + 1:L["x1"]].astype(np.int16)
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    pols, fs, hs, amps = [], [], [], []
    for pol, mask, ch, base, table in ((0, (r > g + 40) & (r > b + 40), 1, 34, AMP_O),
                                       (1, (g > r + 30) & (g > b + 30), 0, 17, AMP_X)):
        ys, xs = np.nonzero(mask)
        lev = np.clip(np.round((sub[ys, xs, ch] - base) / 17).astype(int), 0, len(table) - 1)
        fs.append(L["f0"] + (xs + 1) / (L["x1"] - L["x0"]) * (L["f1"] - L["f0"]))
        hs.append(L["h0"] + (L["y0"] - (ys + L["y1"] + 1)) / (L["y0"] - L["y1"]) * (L["h1"] - L["h0"]))
        amps.append(table[lev]); pols.append(np.full(len(xs), pol))
    pol, f, h, a = (np.concatenate(v) for v in (pols, fs, hs, amps))
    off = parus.OFFSET_DB if offset_db is None else offset_db
    v = np.clip(a - off, 0, parus.SPAN_DB)
    x = _raster(pol, f, h, v * 255.0 / parus.SPAN_DB)
    return x, {"pol": pol, "f": f, "h": h, "v": np.clip(a - 6, 0, 24) / 24}, {"layout": "ipg"}


def decode_axes_layout(im: np.ndarray, layout: str, echo_value: int = ECHO_VALUE, fr=None):
    fr, f, h, info = axes(im, layout, fr)
    if f is None or h is None:
        raise ValueError(f"оси {layout} не прочитаны (частота {len(info['freq_labels'])} подписей, "
                         f"высота {len(info['height_labels'])})")
    t, b, l, r = fr
    sub = im[t + 1:b, l + 1:r]
    ys, xs = np.nonzero((sub.max(2).astype(np.int16) - sub.min(2)) > 60)   # насыщенные пиксели = эхо
    px = sub[ys, xs].astype(np.int16)
    xg = np.zeros(len(px), bool)
    for c in (LOWELL_X if layout == "lowell" else DIAS_X):                 # палитра X — только по пикселям эха
        xg |= np.abs(px - c).sum(1) < 40
    pol = xg.astype(int)
    fm, hk = f[0] * (xs + l + 1) + f[1], h[0] * (ys + t + 1) + h[1]
    meta = {"layout": layout, "f_range": (f[0] * l + f[1], f[0] * r + f[1]), "h_range": (h[0] * b + h[1], h[0] * t + h[1]),
            "fit_residual": {"f_MHz": f[2], "h_km": h[2]}, "labels": {"f": f[3], "h": h[3]}}
    return _raster(pol, fm, hk, echo_value), {"pol": pol, "f": fm, "h": hk, "v": np.full(len(fm), 0.8)}, meta


def decode(im: np.ndarray, layout: str | None = None, echo_value: int = ECHO_VALUE, offset_db: float | None = None):
    fr = None
    if layout is None:
        layout, fr = detect(im, with_frame=True)
    if layout == "ipg":
        return decode_ipg(im, offset_db)
    if layout in ("lowell", "dias"):
        return decode_axes_layout(im, layout, echo_value, fr)
    raise ValueError(f"макет картинки {im.shape[1]}×{im.shape[0]} не распознан (ИПГ, Lowell, DIAS)")


# ----------------------------------------------------------------------------- шаблоны цифр
def build_templates(layout: str, samples) -> tuple[list, int]:
    """samples: [(картинка RGB, первая подпись частоты, подписи высоты сверху вниз или None)].
    Подписи частоты идут first, first+1, …; глифы с известной цифрой → DATA/digits_<layout>.npz."""
    T, D = [], []
    for im, first, heights in samples:
        fr = frame(im)
        t, b, l, r = fr
        d = _dark(im, 300)
        fbox, hbox = _label_boxes(layout, fr, im.shape)
        R = REGIONS[layout]
        for k, (_, _, glyphs) in enumerate(_labels(d, fbox[0], fbox[1], fbox[2], fbox[3], R["gap_label"])):
            digits = str(first + k)
            if len(digits) == len(glyphs):
                for ch, g in zip(digits, glyphs):
                    T.append(_norm(g)); D.append(int(ch))
        if heights:
            rows = d[max(0, t - 8):b + 9, hbox[0]:hbox[1]].any(1)
            labs, y, off = [], 0, max(0, t - 8)
            while y < len(rows):
                if not rows[y]:
                    y += 1
                    continue
                s = y
                while y < len(rows) and rows[y]:
                    y += 1
                if y - s >= 5:
                    labs += [g for _, _, g in _labels(d, off + s, off + y, hbox[0], hbox[1], R["gap_h"])]
            for v, glyphs in zip(heights, labs):
                if len(str(v)) == len(glyphs):
                    for ch, g in zip(str(v), glyphs):
                        T.append(_norm(g)); D.append(int(ch))
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / f"digits_{layout}.npz", T=np.array(T), D=np.array(D))
    _tpl.cache_clear()
    return sorted(set(D)), len(D)
