"""plotdata.py — данные для рисунка ионограммы на странице (ionsvc/static/ionplot.js рисует SVG сам).

Растром идёт только эхо: PNG в data:URI, 80 пикселей на МГц и 1 пиксель на км, O и X — своими цветами,
прозрачность по силе эха. Разметка сети — векторами: контуры областей классов (contourpy по маске 128×128,
граница посередине между ячейками), центральные линии следов (pyon.scaler.trace_from_mask), профиль fp(h).
Эталон (ARTIST или автоскейлинг «Паруса») — его следы и профиль. Подписи на рисунке — из характеристик.
Цвета O/X и слоёв проверены валидатором палитры (CVD и контраст на белом): см. ionplot.js.
"""
from __future__ import annotations

import base64
import io
import math

import contourpy
import numpy as np
from PIL import Image

from pyon import canon, scaler

LAYERS = ("F2", "F1", "E", "Es")
PX_PER_MHZ, PX_PER_KM = 80, 1.0
ECHO_RGB = {0: (0xC0, 0x39, 0x2B), 1: (0x00, 0x89, 0x7B)}     # O, X — ionplot.js: ECHO
MARKS = ("foF2", "foF1", "foE", "foEs", "fxI", "fmin", "hF", "hF2", "hE", "hEs", "hmF2")


def _num(v, nd: int = 3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _line(f, h, nd_f: int = 3, nd_h: int = 1) -> list:
    f, h = np.asarray(f, float), np.asarray(h, float)
    k = np.isfinite(f) & np.isfinite(h)
    return [[round(float(a), nd_f), round(float(b), nd_h)] for a, b in zip(f[k], h[k])]


def f_max(s, pm: np.ndarray, chars: dict) -> float:
    """Правая граница рисунка: по разметке — конец следов сети и эталона, foF2 и fxI + 1,5 МГц; без разметки —
    по эху (99,5 % частот + 1 МГц). Шум картинок (точки до 16 МГц) границу не раздвигает."""
    his = [float(canon.f_axis[c]) for c in np.flatnonzero((pm > 0).sum(0) >= 2)[-1:]]
    his += [float(np.nanmax(f)) for f, _ in (s.ref_traces or {}).values() if len(f)]
    his += [float(chars[k]) for k in ("foF2", "fxI") if isinstance(chars.get(k), float) and math.isfinite(chars[k])]
    if his:
        hi = max(his) + 1.5
    elif s.points is not None and len(s.points["f"]):
        hi = float(np.nanpercentile(s.points["f"], 99.5)) + 1.0
    elif s.x.any():
        hi = float(canon.f_axis[np.flatnonzero(s.x.max(axis=(0, 1)) > 0)[-1]]) + 1.0
    else:
        hi = 6.0
    return float(min(16.0, max(6.0, math.ceil(hi * 2) / 2)))


def echo_png(s, f0: float, f1: float) -> tuple[str, list]:
    """Эхо → (PNG RGBA в data:URI, охват [f_a, f_b, h_a, h_b]): ячейка исходного разрешения закрашивается
    целиком, из O и X в ячейке — сильнее."""
    h0, h1 = canon.H_MIN, canon.H_MAX
    if s.points is not None and len(s.points["f"]):
        P = s.points
        fu, hu = np.unique(np.round(P["f"], 4)), np.unique(np.round(P["h"], 2))
        df = float(np.median(np.diff(fu))) if len(fu) > 1 else 0.05
        dh = float(np.median(np.diff(hu))) if len(hu) > 1 else 3.0
        df, dh = min(max(df, 0.01), 0.2), min(max(dh, 0.5), 10.0)
        nf, nh = max(1, int(math.ceil((f1 - f0) / df))), max(1, int(math.ceil((h1 - h0) / dh)))
        grid = np.zeros((2, nh, nf))
        fi = np.floor((np.asarray(P["f"], float) - f0) / df).astype(int)
        hi = np.floor((np.asarray(P["h"], float) - h0) / dh).astype(int)
        k = (fi >= 0) & (fi < nf) & (hi >= 0) & (hi < nh)
        np.maximum.at(grid, (np.asarray(P["pol"])[k].astype(int).clip(0, 1), hi[k], fi[k]), np.asarray(P["v"], float)[k])
        ext = [f0, f0 + nf * df, h0, h0 + nh * dh]
    else:                                                   # каноническая матрица 128×128: ячейка — вокруг узла оси
        df, dh = canon.f_axis[1] - canon.f_axis[0], canon.h_axis[1] - canon.h_axis[0]
        nf_keep = int(np.searchsorted(canon.f_axis, f1, side="right"))
        grid = s.x[:, :, :nf_keep].astype(float) / 255.0
        ext = [canon.F_MIN - df / 2, canon.f_axis[nf_keep - 1] + df / 2, h0 - dh / 2, h1 + dh / 2]
    v = np.where(grid[0] >= grid[1], grid[0], grid[1])
    pol = (grid[1] > grid[0]).astype(int)
    rgba = np.zeros(v.shape + (4,), np.uint8)
    for p, rgb in ECHO_RGB.items():
        rgba[(pol == p) & (v > 0), :3] = rgb
    rgba[..., 3] = np.where(v > 0, np.round(255 * (0.25 + 0.75 * np.clip(v, 0, 1))), 0).astype(np.uint8)
    W, H = int(round((ext[1] - ext[0]) * PX_PER_MHZ)), int(round((ext[3] - ext[2]) * PX_PER_KM))
    img = Image.fromarray(rgba[::-1], "RGBA").resize((max(W, 1), max(H, 1)), Image.NEAREST)   # строка 0 — верх
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), [round(float(e), 4) for e in ext]


def mask_shapes(pm: np.ndarray) -> dict:
    """Контуры областей каждого слоя в координатах (f МГц, h′ км); маска обрамлена нулями — контуры замкнуты."""
    fa, ha = canon.f_axis, canon.h_axis
    df, dh = fa[1] - fa[0], ha[1] - ha[0]
    x = np.concatenate([[fa[0] - df], fa, [fa[-1] + df]])
    y = np.concatenate([[ha[0] - dh], ha, [ha[-1] + dh]])
    out = {}
    for cls in LAYERS:
        m = pm == canon.CLASSES.index(cls)
        if not m.any():
            continue
        z = np.zeros((len(y), len(x)))
        z[1:-1, 1:-1] = m
        lines = contourpy.contour_generator(x, y, z, line_type="Separate").lines(0.5)
        out[cls] = [_line(l[:, 0], l[:, 1]) for l in lines if len(l) >= 3]
    return out


def build(s, res: dict) -> dict:
    pm = res["pm_final"]
    f0, f1 = canon.F_MIN, f_max(s, pm, res["chars_final"])
    traces = {}
    for cls in LAYERS:
        fq, hv = scaler.trace_from_mask(pm, canon.CLASSES.index(cls))
        if len(fq):
            traces[cls] = _line(fq, hv)
    fp = res.get("fp")
    prof = _line(fp, canon.h_axis, 3, 1) if fp is not None else []
    ref_prof = []
    if s.ref_profile is not None and len(s.ref_profile[0]):          # нижняя часть, как у сети: до максимума fp
        rf, rh = (np.asarray(a, float) for a in s.ref_profile)
        o = np.argsort(rh)
        rf, rh = rf[o], rh[o]
        top = int(np.nanargmax(rf)) if np.isfinite(rf).any() else -1
        ref_prof = _line(rf[:top + 1], rh[:top + 1]) if top >= 0 else []
    pols = sorted(set(np.asarray(s.points["pol"]).astype(int).tolist())) if s.points is not None and len(s.points["f"]) \
        else [p for p in (0, 1) if s.x[p].any()]
    chars = res["chars_final"]
    echo, echo_ext = echo_png(s, f0, f1)
    return {
        "f": [f0, f1], "h": [canon.H_MIN, canon.H_MAX], "echo": echo, "echo_extent": echo_ext, "echo_pols": pols,
        "echo_kind": "сырьё" if s.points is not None and s.source in ("RSF", "SBF", "ПАРУС") else
                     ("картинка" if s.source.startswith("КАРТИНКА") else "матрица 128×128"),
        "mask": mask_shapes(pm), "traces": traces, "profile": prof if len(prof) > 3 else [],
        "ref_traces": {k: _line(*v) for k, v in (s.ref_traces or {}).items() if len(v[0])},
        "ref_profile": ref_prof, "ref_name": (s.reference_name or "эталон").split(" ")[0] if s.reference_name else None,
        "marks": {k: _num(chars.get(k)) for k in MARKS},
        "ref_marks": {k: _num((s.reference or {}).get(k)) for k in MARKS} if s.reference else None,
        "gyro": _num(s.gyro),
    }
