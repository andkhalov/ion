"""Тесты модуля service/ (pytest; запуск из service/: .venv/bin/python -m pytest -q tests).

Данные: образцы Щирого в ../data/*samples* (есть на сервере); образец «Паруса» — local/samples/parus
(скачивается из хранилища ionogram, в git не кладётся) — при его отсутствии тест пропускается.
Тест онтологии ходит в GraphDB (репозиторий scilib_ion) — помечен integration.
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ionsvc import config, formats, lowell, parus, picture

S = config.ION / "data/RSF-samples-w-img-n-sao-n-dft"
PARUS = config.LOCAL / "samples/parus"


def test_kind_detection():
    rsf = S / "ionogram/JI91J_2022001000000.RSF"
    sao = S / "scaled/JI91J_2022001000000.SAO"
    png = S / "image/JI91J_2022001000000_IO.PNG"
    dft = next((S / "drift").glob("*.DFT"))
    assert formats.kind_of(rsf.name, rsf.read_bytes()) == "rsf"
    assert formats.kind_of(sao.name, sao.read_bytes()) == "sao"
    assert formats.kind_of(png.name, png.read_bytes()) == "png"
    assert formats.kind_of(dft.name, dft.read_bytes()) == "dft"


def test_rsf_raster_equals_paper_loader():
    """Путь загрузки сервиса даёт ту же матрицу, что read_canon статьи (бит в бит)."""
    from pyon import digi_formats as dfm
    rsf = S / "ionogram/JI91J_2022001000000.RSF"
    it = formats.Item(rsf.name, rsf.read_bytes(), "rsf", formats.stem_of(rsf.name))
    s = formats.digisonde(it, None, points=False)
    assert np.array_equal(s.x, dfm.read_canon(rsf))


def test_lowell_axes_on_sample():
    im = np.asarray(Image.open(S / "image/JI91J_2022001000000_IO.PNG").convert("RGB"))
    fr, f, h, info = lowell.axes(im)
    assert [v for _, v in info["freq_labels"]] == list(range(1, 13))
    assert abs(f[0] * fr[2] + f[1] - 1.0) < 0.05 and abs(h[0] * fr[1] + h[1] - 80) < 3


@pytest.mark.skipif(not (PARUS / "479331.bin").exists(), reason="нет образца «Паруса» в local/samples/parus")
def test_parus_full_parse_and_trace():
    ion = parus.parse_bin((PARUS / "479331.bin").read_bytes())
    assert ion.consumed == ion.size and len(ion.freqs_khz) == 648
    items = {"parus_bin": formats.Item("479331.bin", (PARUS / "479331.bin").read_bytes(), "parus_bin", "479331"),
             "parus_passport": formats.Item("479331.csv", (PARUS / "479331.csv").read_bytes(), "parus_passport", "479331"),
             "parus_scaled": formats.Item("479331_sc.csv", (PARUS / "479331_sc.csv").read_bytes(), "parus_scaled", "479331")}
    s = formats.parus_sounding(items)
    assert s.station == "34502" and s.time.startswith("2025-01-01T00:00") and abs(s.reference["foF2"] - 2.57) < 1e-6
    assert s.x[0].any() and s.x[1].any()


def test_unknown_picture_is_reported():
    import io
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(buf, "PNG")            # нет рамки графика — макет не распознан
    with pytest.raises(picture.Unsupported):
        picture.load("blank.png", buf.getvalue())


def test_dias_picture_axes():
    """Макет DIAS (образец Рима): оси 1–17 МГц × ≈46–647 км по распознанным подписям."""
    from pyon import pictures
    im = np.asarray(Image.open(config.ION / "data/SBF-samples-w-img-n-sao/image/RO041_2022001000000_IO.PNG").convert("RGB"))
    x, pts, meta = pictures.decode(im)
    assert meta["layout"] == "dias" and meta["labels"]["f"] >= 15 and meta["labels"]["h"] >= 12
    assert abs(meta["f_range"][0] - 1.0) < 0.1 and abs(meta["h_range"][1] - 650) < 10 and x[0].any() and x[1].any()


@pytest.mark.integration
def test_ontology_parity_with_reference():
    from ionsvc.onto import Checker, codes
    from ionsvc.onto_cases import regression_cases
    from pyon import validate as vd
    ck, vocab = Checker(), vd.load_vocabulary()
    for title, scene, *_ in regression_cases()[:6]:
        ref, got = vd.validate_scene(scene, vocab, verbose=False), ck.check(scene, keep=False)
        assert ref["hygiene_ok"] == got["hygiene_ok"] and codes(ref["violations"]) == codes(got["violations"]), title


def test_parus_variants_synthetic():
    """Варианты записи, найденные на выборке 2012–2025: код антенны 0/4/8 во втором поле и метка
    nO = nX = 255 («частота не принята», блоков нет) — разбор обязан дойти до конца файла."""
    import struct
    rec = struct.Struct("<HHHBBBBBBB")
    data = rec.pack(1000, 4, 20, 100, 10, 0, 7, 7, 1, 0) + struct.pack("<IH", 120000, 3) + bytes([20, 30, 25]) \
        + rec.pack(1020, 0, 20, 100, 10, 0, 0, 0, 255, 255) \
        + rec.pack(1040, 8, 20, 100, 10, 0, 9, 9, 0, 1) + struct.pack("<IH", 300000, 2) + bytes([40, 41])
    assert parus.is_parus_bin(data)
    ion = parus.parse_bin(data)
    assert ion.consumed == len(data) and list(ion.freqs_khz) == [1000, 1020, 1040]
    assert [(p, f) for p, f, _, _ in ion.echoes] == [(0, 1000), (1, 1040)]


def test_model_routing(monkeypatch):
    """Маршрут по источнику: указанный источник — своя сеть (общий контур GraphDB), остальные — модель статьи."""
    from ionsvc.service import Service
    monkeypatch.setattr(config, "MODELS", {"e7": (config.WEIGHTS, "проверка маршрута")})
    monkeypatch.setattr(config, "ROUTE", {"КАРТИНКА-DIAS": "e7", "ПАРУС": "нет-такой"})
    svc = Service()
    key, eng = svc.engine_for("КАРТИНКА-DIAS")
    assert key == "e7" and eng is not svc.engine and eng.checker is svc.engine.checker
    assert svc.engine_for("RSF") == ("paper", svc.engine)
    assert svc.engine_for("ПАРУС") == ("paper", svc.engine)          # ключ без модели — модель статьи
