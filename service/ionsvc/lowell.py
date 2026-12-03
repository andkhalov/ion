"""lowell.py — картинки Lowell → каноническая матрица: Ion2Png (NOAA, 700×600) и портал DIDBase (GIRO, 900×600).

Оси читаются с самой картинки: рамка графика — самые длинные тёмные линии; подписи под рамкой
(частота, МГц) и слева от неё (действующая высота, км) распознаются по шаблонам цифр
(data/lowell_digits.npz; строятся командой `python -m ionsvc.lowell templates` по образцам с известными
подписями частоты 1…12 и 1…15). Шкала — линейная подгонка «центр подписи → значение» с отбраковкой
выбросов; вместе со шкалой возвращается невязка (контроль распознавания).

Эхо: цвета направлений прихода (легенда NNE…Nnw, X−, X+). X− и X+ (зелёные) → канал X, остальные
насыщенные цвета → O; чёрное (профиль, текст), серое (сетка) и белое — не эхо. Амплитуды на картинке
нет: эхо получает постоянное значение ECHO_VALUE. Подбор на картинках Ion2Png DB049 2015 (99 сеансов,
эталон ARTIST): яркость 170 → медиана |ΔfoF2| 3,0 МГц, 120 → 0,15, 80 → 0,070, 50 → 0,065, 40 → 0,081,
20 → 0,10 (10 % без следа), 10 → 0,89; яркое эхо делает слабое эхо и помехи «сильным следом» для сети,
обученной на амплитудах RSF. Проверка выбранного значения — на картинках GIRO (docs/03-benchmarks.md §2).
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from pyon import canon

TEMPLATES = Path(__file__).parent / "data/lowell_digits.npz"
GLYPH = (14, 10)                       # нормированный размер шаблона цифры (строк, столбцов)
ECHO_VALUE = 50                        # uint8 (≈ 4,7 дБ над порогом); подбор — bench/sources.py, docs/03-benchmarks.md §2
GREEN_X = [(0, 130, 0), (0, 128, 0), (132, 186, 99), (129, 184, 96)]
NAME = re.compile(r"([A-Z0-9]{5})[-_](\d{4})-?(\d{2})-?(\d{2})T?(\d{2})-?(\d{2})-?(\d{2})")
NAME_DOY = re.compile(r"([A-Z0-9]{5})_(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


def _dark(im: np.ndarray, thr: int = 300) -> np.ndarray:
    return im.astype(int).sum(2) < thr


def frame(im: np.ndarray):
    """(top, bottom, left, right) рамки графика или None."""
    d = _dark(im, 60)
    H, W = d.shape
    rows = [y for y in range(H) if d[y].sum() > 0.5 * W]
    cols = [x for x in range(W) if d[:, x].sum() > 0.5 * H]
    if len(rows) < 2 or len(cols) < 2:
        return None
    return min(rows), max(rows), min(cols), max(cols)


def is_lowell(im: np.ndarray) -> bool:
    fr = frame(im)
    if fr is None:
        return False
    t, b, l, r = fr
    # легенда направлений справа от рамки: насыщенные плашки, среди них зелёные X− / X+
    leg = im[t:b, r + 2:].astype(int)
    if not leg.size:
        return False
    sat = leg.max(2) - leg.min(2)
    greens = sum(int((np.abs(leg - np.array(c)).sum(2) < 12).sum() > 40) for c in GREEN_X)
    return (sat > 80).mean() > 0.05 and greens >= 2


def _segments(mask: np.ndarray, min_gap: int = 2):
    """Разбить строку текста на символы по пустым столбцам (≥ min_gap подряд)."""
    cols = mask.any(0)
    segs, x, W = [], 0, len(cols)
    while x < W:
        if not cols[x]:
            x += 1
            continue
        s = x
        gap = 0
        while x < W and gap < min_gap:
            gap = gap + 1 if not cols[x] else 0
            x += 1
        segs.append((s, x - gap))
    return segs


def _split_glyphs(sub: np.ndarray):
    """Цифры подписи: разрез по любому пустому столбцу (у Ion2Png в подписях высоты зазор 1 пкс),
    затем узкий осколок ≤ 2 пкс, отстоящий на 1 столбец от соседа, приклеивается к нему (засечка «1» у GIRO)."""
    segs = _segments(sub, 1)
    out = []
    for s, e in segs:
        if out and (out[-1][1] - out[-1][0] <= 2) and s - out[-1][1] <= 1 and e - out[-1][0] <= 8:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _norm(g: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(g)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H, W = GLYPH
    yi = (np.arange(H) * g.shape[0] / H).astype(int)
    xi = (np.arange(W) * g.shape[1] / W).astype(int)
    return g[np.ix_(yi, xi)].astype(np.float32)


def _labels(d: np.ndarray, y0: int, y1: int, x0: int, x1: int, min_gap_label: int = 5):
    """Подписи в прямоугольнике: [(центр x, центр y, [глифы])]. Подписи разделены ≥ min_gap_label пустыми столбцами."""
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


def _read(glyphs, tpl) -> int | None:
    if tpl is None or not glyphs:
        return None
    T, D = tpl
    s = ""
    for g in glyphs:
        if g.shape[1] > 2.2 * g.shape[0]:       # засечка/черта, не цифра
            return None
        n = _norm(g)
        score = ((T == n[None]).mean((1, 2)))
        k = int(np.argmax(score))
        if score[k] < 0.75:
            return None
        s += str(int(D[k]))
    return int(s) if s else None


def _tpl():
    if not TEMPLATES.exists():
        return None
    z = np.load(TEMPLATES)
    return z["T"], z["D"]


def _fit(pairs, step_hint=None):
    """Линейная шкала по парам (пиксель, значение) с отбраковкой выбросов → (a, b, невязка, n)."""
    p = np.array(pairs, float)
    if len(p) < 3:
        return None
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


def axes(im: np.ndarray):
    """Шкалы частоты и высоты: f(x) = af·x + bf, h(y) = ah·y + bh (+ контроль)."""
    fr = frame(im)
    t, b, l, r = fr
    d = _dark(im, 300)
    tpl = _tpl()
    xl = _labels(d, b + 7, min(b + 26, im.shape[0]), l - 20, r + 20)
    fx = [(cx, v) for cx, _, g in xl if (v := _read(g, tpl)) is not None and v < 40]
    # подписи высоты: столбцы [l−48, l−8) — без засечек у самой рамки и без таблицы характеристик;
    # строки текста — по пустым строкам
    yl, x0, x1 = [], max(0, l - 48), l - 8
    rows = d[t - 8:b + 9, x0:x1].any(1)
    y, H = 0, len(rows)
    while y < H:
        if not rows[y]:
            y += 1
            continue
        s = y
        while y < H and rows[y]:
            y += 1
        if y - s >= 6:
            for cx, cy, g in _labels(d, t - 8 + s, t - 8 + y, x0, x1, 4):
                v = _read(g, tpl)
                if v is not None:
                    yl.append((cy, v))
    f = _fit(fx)
    h = _fit(yl)
    return fr, f, h, {"freq_labels": fx, "height_labels": yl}


def decode(im: np.ndarray, value: int = ECHO_VALUE):
    fr, f, h, info = axes(im)
    if f is None or h is None:
        raise ValueError(f"не удалось прочитать оси Lowell (частота {len(info['freq_labels'])} подписей, "
                         f"высота {len(info['height_labels'])})")
    t, b, l, r = fr
    sub = im[t + 1:b, l + 1:r].astype(int)
    sat = sub.max(2) - sub.min(2)
    echo = sat > 60
    xg = np.zeros(echo.shape, bool)
    for c in GREEN_X:
        xg |= np.abs(sub - np.array(c)).sum(2) < 40
    ys, xs = np.nonzero(echo)
    pol = xg[ys, xs].astype(int)
    X, Y = xs + l + 1, ys + t + 1
    fm = f[0] * X + f[1]
    hk = h[0] * Y + h[1]
    out = np.zeros((2, canon.NH, canon.NF), np.uint8)
    jf = np.round((fm - canon.F_MIN) / (canon.F_MAX - canon.F_MIN) * (canon.NF - 1)).astype(int)
    jh = np.round((hk - canon.H_MIN) / (canon.H_MAX - canon.H_MIN) * (canon.NH - 1)).astype(int)
    ok = (jf >= 0) & (jf < canon.NF) & (jh >= 0) & (jh < canon.NH)
    out[pol[ok], jh[ok], jf[ok]] = value
    rng = {"f": (f[0] * l + f[1], f[0] * r + f[1]), "h": (h[0] * b + h[1], h[0] * t + h[1]),
           "fit_residual": {"f_MHz": f[2], "h_km": h[2]}, "labels": {"f": f[3], "h": h[3]},
           "points": {"pol": pol, "f": fm, "h": hk, "v": np.full(len(fm), 0.8)}}   # яркость показа, не входа сети
    return out, rng


def load(name: str, im: np.ndarray):
    from ionsvc.formats import station_info
    from ionsvc.pipeline import Sounding
    x, rng = decode(im)
    code = t = None
    m = NAME.search(name)
    if m:
        code = m.group(1)
        t = datetime(*map(int, m.groups()[1:])).isoformat()
    else:
        m = NAME_DOY.search(name)
        if m:
            from datetime import timedelta
            code = m.group(1)
            y, doy, hh, mi, ss = map(int, m.groups()[1:])
            t = (datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mi, seconds=ss)).isoformat()
    st = station_info(code)
    s = Sounding(x=x, source="КАРТИНКА-LOWELL", name=name, station=code, station_name=st.get("name"), time=t,
                 lat=st.get("lat"), lon=st.get("lon"), files=[name], points=rng["points"])
    if st.get("gyro"):
        s.gyro, s.gyro_src = st["gyro"], f"станция {code} (медиана SAO корпуса)"
    s.notes.append(f"вход восстановлен с картинки Lowell: оси {rng['f'][0]:.2f}–{rng['f'][1]:.2f} МГц × "
                   f"{rng['h'][0]:.0f}–{rng['h'][1]:.0f} км (подписей {rng['labels']['f']} + {rng['labels']['h']}); "
                   "амплитуды на картинке нет — эхо одной яркости")
    s.notes.append("точность по картинке Lowell: медиана |ΔfoF2| 0,065–0,105 МГц, грубых 8–9 % против ARTIST "
                   "(у RSF того же сеанса 0,04–0,07 и 2 %; docs/03-benchmarks.md)")
    return s


def build_templates(samples):
    """samples: [(путь, первая подпись частоты)] — подписи под рамкой идут 1, 2, 3, … МГц."""
    from PIL import Image
    T, D = [], []
    for path, first in samples:
        im = np.asarray(Image.open(path).convert("RGB"))
        t, b, l, r = frame(im)
        d = _dark(im, 300)
        for k, (cx, cy, glyphs) in enumerate(_labels(d, b + 7, min(b + 26, im.shape[0]), l - 20, r + 20)):
            digits = str(first + k)
            if len(digits) != len(glyphs):
                continue
            for ch, g in zip(digits, glyphs):
                T.append(_norm(g)); D.append(int(ch))
    np.savez_compressed(TEMPLATES, T=np.array(T), D=np.array(D))
    return sorted(set(D)), len(D)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "templates":
    print(build_templates([(p, 1) for p in sys.argv[2:]]))
