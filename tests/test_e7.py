"""Тесты этапа E7 (research/09-finetune.md): pyon.parus, pyon.pictures, наборы данных pyon.loader.

Данные — на сервере: data/parus/zips (архивы «Паруса»), образцы Щирого (Ion2Png, DIAS); нет данных — пропуск.
"""
from pathlib import Path

import numpy as np
import pytest

from pyon import canon, parus, pictures

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data/parus/zips/2025.zip"
ION2PNG = ROOT / "data/RSF-samples-w-img-n-sao-n-dft/image/JI91J_2022001000000_IO.PNG"
DIAS = ROOT / "data/SBF-samples-w-img-n-sao/image/RO041_2022001000000_IO.PNG"


def _im(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def test_densify_closes_gaps():
    f, h = parus.densify(np.array([1.2, 1.5, 1.9]), np.array([300.0, 320.0, 400.0]))
    assert f[0] == pytest.approx(1.2) and f[-1] == pytest.approx(1.9, abs=0.02) and np.all(np.diff(f) > 0)
    assert np.interp(1.7, f, h) == pytest.approx(360.0, abs=1.0)


@pytest.mark.skipif(not ZIP.exists(), reason="нет data/parus/zips/2025.zip")
def test_parus_session_labels():
    zr = parus.ZipReader(ZIP.parent)
    s = zr.session("2025.zip", "479331", "F2o")
    ion = parus.parse_bin(s["bin"])
    assert ion.consumed == ion.size
    sc_text = s["scaled"].decode()
    prof = parus.profile_from_sc(sc_text)
    assert prof is not None and abs(np.max(prof[0]) - 2.58) < 0.01            # fp max ≈ foF2 «Паруса» 2,57
    sao = parus.pseudo_sao(s["traces"], parus.parse_scaled(sc_text), prof)
    y = canon.masks_from_sao(sao)
    cols = np.flatnonzero((y == canon.CLASSES.index("F2")).any(0))
    assert len(cols) >= 10 and np.all(np.diff(cols) == 1)                    # след сплошной (уплотнён)


@pytest.mark.skipif(not ION2PNG.exists(), reason="нет образца Ion2Png")
def test_lowell_decode_and_axis_cache():
    im = _im(ION2PNG)
    pictures._AXES_CACHE.clear()
    x, pts, meta = pictures.decode(im)
    assert meta["layout"] == "lowell" and meta["labels"]["f"] == 12 and abs(meta["f_range"][0] - 1.0) < 0.05
    assert len(pictures._AXES_CACHE) == 1 and x[0].any() and x[1].any()
    x2, _, _ = pictures.decode(im)                                           # вторая — из кэша шкал, то же
    assert np.array_equal(x, x2)


@pytest.mark.skipif(not DIAS.exists(), reason="нет образца DIAS")
def test_dias_layout():
    x, pts, meta = pictures.decode(_im(DIAS))
    assert meta["layout"] == "dias" and abs(meta["h_range"][1] - 650) < 10 and meta["fit_residual"]["h_km"] < 3


def test_unknown_layout():
    assert pictures.detect(np.full((200, 300, 3), 255, np.uint8)) is None


@pytest.mark.skipif(not ZIP.exists(), reason="нет архивов «Паруса»")
def test_parus_dataset_shapes():
    import pandas as pd
    from pyon import loader as L
    ds = L.ParusDataset(pd.DataFrame({"zip": ["2025.zip"], "id": ["479331"], "traces": ["F2o"]}), train=True)
    x, y, p, r = ds[0]
    assert tuple(x.shape) == (2, canon.NH, canon.NF) and tuple(y.shape) == (canon.NH, canon.NF)
    assert tuple(p.shape) == (canon.NH,) and r.shape[0] == len(L.REF_CHARS) and abs(float(r[0]) - 2.57) < 1e-6


def test_block_mix_sampler():
    from pyon.loader import BlockMixSampler
    s = BlockMixSampler([100000, 50000, 20000], [0.5, 0.3, 0.2], 19968, block=2048, seed=0, piece=8)
    a = np.array(list(s))
    src = np.digitize(a, [100000, 150000])
    assert len(a) == 19968 and abs((src == 0).mean() - 0.5) < 0.03 and abs((src == 2).mean() - 0.2) < 0.03
    pieces = a.reshape(-1, 8)
    assert np.all(np.diff(pieces, axis=1) == 1)                              # кусок — подряд (чтение с диска)
    assert np.mean([len(set(x)) > 1 for x in src.reshape(-1, 64)]) > 0.9    # пакет смешан по источникам
    s.set_epoch(1)
    assert not np.array_equal(np.array(list(s))[:64], a[:64])                # эпохи различаются


def test_report_statistics():
    from pyon.finetune_report import mcnemar_exact, wilson
    lo, hi = wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.2775, abs=1e-3)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625) and mcnemar_exact(3, 3) == 1.0 and mcnemar_exact(0, 0) == 1.0


def test_track_stats_and_figure(tmp_path):
    from pyon.finetune_test import track_stats, tracks_figure
    ref = np.array([5.0, 5.5, 6.0, 6.5, np.nan, 7.0, 7.5, 8.0])
    s = track_stats(ref + 0.1, ref)
    assert s["n_ok"] == 7 and s["rmse"] == pytest.approx(0.1) and s["r"] == pytest.approx(1.0) and s["gross"] == 0.0
    g = ref.copy(); g[0] = 9.0                                                 # один грубый промах: 4 МГц
    assert track_stats(g, ref)["gross"] == pytest.approx(1 / 7) and track_stats(g, ref)["med_abs"] == 0.0
    assert np.isnan(track_stats(np.full(8, np.nan), ref)["rmse"])              # нет значений — NaN, а не ошибка
    day = {"src": "parus", "station": "34502", "date": "2024-01-01", "disturbed": 0, "n": 8, "hours": list(range(8)),
           "ref": [None if np.isnan(v) else v for v in ref]}
    for n in ("start", "u_a"):
        day[n] = track_stats(ref + 0.2, ref) | {"foF2": [None if np.isnan(v) else v + 0.2 for v in ref]}
    p = tracks_figure({"runs": ["start", "u_a"], "days": {"parus_2024-01-01_спок": day}}, tmp_path / "t.png")
    assert p.exists() and p.stat().st_size > 1000
