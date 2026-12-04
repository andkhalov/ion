"""Тесты страницы и образцов (pytest; из service/): данные рисунка (plotdata), рисунок ionplot.js (node, если есть),
опись образцов service/samples/ и её API, сопоставление картинки ИПГ с разметкой «Паруса».

Образцы собираются из корпуса (`python -m ionsvc.samples build`); без них тесты образцов пропускаются.
Сеть — на CPU и без онтологии: GraphDB для этих тестов не нужен.
"""
import base64
import io
import json
import shutil
import subprocess
import zipfile

import numpy as np
import pytest
from PIL import Image

from ionsvc import config, formats, plotdata, samples

HAVE_SAMPLES = samples.CATALOG.exists()
need_samples = pytest.mark.skipif(not HAVE_SAMPLES, reason="нет service/samples (python -m ionsvc.samples build)")


@pytest.fixture(scope="module")
def engine():
    from ionsvc.pipeline import Engine
    return Engine(device="cpu", ontology=False)


def _sounding(fmt, sid):
    paths = samples.session_files(fmt, sid)
    sounds, skipped = formats.soundings([(p.name, p.read_bytes()) for p in paths])
    assert not skipped and len(sounds) == 1, skipped
    return sounds[0]


@need_samples
def test_samples_catalog_complete():
    cat = samples.catalog()
    assert [f["id"] for f in cat["formats"]] == [f["id"] for f in samples.FORMATS]
    for f in cat["formats"]:
        assert len(f["sessions"]) == 5, f["id"]
        for s in f["sessions"]:
            for x in s["files"]:
                p = samples.DIR / f["id"] / x["name"]
                assert p.exists() and p.stat().st_size == x["size"]
            assert isinstance(s["reference"].get("foF2"), float), (f["id"], s["id"])     # эталон с foF2


@need_samples
def test_each_format_groups_into_one_session_with_reference():
    for f in samples.catalog()["formats"]:
        s = _sounding(f["id"], f["sessions"][0]["id"])
        assert s.reference is not None and s.reference_name, f["id"]
        assert len(s.files) == len(f["sessions"][0]["files"]), f["id"]                 # все файлы сеанса учтены


@need_samples
def test_ipg_picture_pairs_parus_markup():
    f = next(f for f in samples.catalog()["formats"] if f["id"] == "picture-ipg")
    s = _sounding("picture-ipg", f["sessions"][0]["id"])
    assert s.source == "КАРТИНКА-ИПГ" and s.reference_name.startswith("Парус-А")
    assert "F2" in s.ref_traces and any(n.endswith("_sc.csv") for n in s.files)


@need_samples
def test_plotdata_structure(engine):
    f = samples.catalog()["formats"][0]
    s = _sounding(f["id"], f["sessions"][0]["id"])
    res = engine.run(s, "test")
    p = plotdata.build(s, res)
    json.dumps(p)                                                    # всё сериализуется
    f0, f1 = p["f"]
    assert f0 == 1.0 and 6.0 <= f1 <= 16.0 and p["h"] == [80.0, 720.0]
    img = Image.open(io.BytesIO(base64.b64decode(p["echo"].split(",", 1)[1])))
    ext = p["echo_extent"]
    assert img.mode == "RGBA" and abs(img.width - (ext[1] - ext[0]) * plotdata.PX_PER_MHZ) <= 1
    assert np.asarray(img)[..., 3].any()                             # эхо есть
    assert "F2" in p["mask"] and "F2" in p["traces"]
    for rings in p["mask"].values():
        for r in rings:
            assert r[0] == r[-1] and len(r) >= 4                     # контуры замкнуты
    for pts in p["traces"].values():
        assert all(f0 <= q[0] <= 15.0 and 80 <= q[1] <= 720 for q in pts)
    assert p["marks"]["foF2"] == pytest.approx(res["chars_final"]["foF2"], abs=1e-3)
    if p["ref_profile"]:
        fp = [q[0] for q in p["ref_profile"]]
        assert fp[-1] == max(fp)                                     # профиль эталона — до максимума (нижняя часть)


@need_samples
def test_ionplot_svg_in_node(engine, tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("нет node")
    f = samples.catalog()["formats"][2]                              # «Парус-А»: все слои и следы эталона
    s = _sounding(f["id"], f["sessions"][0]["id"])
    p = plotdata.build(s, engine.run(s, "test"))
    (tmp_path / "p.json").write_text(json.dumps(p))
    js = (f"const P=require({json.dumps(str(config.SERVICE / 'ionsvc/static/ionplot.js'))});"
          f"const p=JSON.parse(require('fs').readFileSync({json.dumps(str(tmp_path / 'p.json'))}));"
          "process.stdout.write(JSON.stringify({on:P.svg(p,{uid:'a'}),off:P.svg(p,{uid:'b',markup:false})}));")
    out = json.loads(subprocess.run([node, "-e", js], capture_output=True, text=True, check=True, timeout=60).stdout)
    on, off = out["on"], out["off"]
    assert on.startswith("<svg") and on.endswith("</svg>") and "url(#a-clip)" in on and 'filter="url(#a-gray)"' in on
    assert ">foF2</tspan>" in on and ">h′F" in on and "Частота f, МГц" in on      # подписи и шкалы
    assert ">foF2</tspan>" not in off and 'filter="url(#b-gray)"' not in off and "эхо O-моды" in off


def test_ui_fragment_and_samples_api():
    """Обработчики вызываются напрямую (без TestClient: httpx в окружении сервиса не нужен; модели не поднимаются)."""
    from fastapi import HTTPException
    from ionsvc import app as appmod
    ui = appmod.ui()
    assert 'id="ion-app"' in ui and "IonPlot" in ui and "/*IONPLOT*/" not in ui
    assert appmod.index().count('id="ion-app"') == 1
    if not HAVE_SAMPLES:
        return
    f = appmod.samples_catalog()["formats"][0]
    name = f["sessions"][0]["files"][0]["name"]
    r = appmod.sample_file(f["id"], name)
    assert r.path == samples.DIR / f["id"] / name
    for bad in ((f["id"], "../samples.json"), ("нет", "файл")):
        with pytest.raises(HTTPException) as e:
            appmod.sample_file(*bad)
        assert e.value.status_code == 404
    z = zipfile.ZipFile(io.BytesIO(appmod.samples_zip(f["id"]).body))
    assert "README.md" in z.namelist() and f"{f['id']}/{name}" in z.namelist()
