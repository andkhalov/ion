"""Тесты локальной версии (из standalone/: .venv/bin/python -m pytest или .venv\\Scripts\\python -m pytest).

  test_env_matches_lock       окружение = requirements.lock (версии всех пакетов), веса — с контрольными суммами
  test_copies_match_repo      копии модулей, онтологии, образцов и весов совпадают с исходниками (только внутри репозитория)
  test_ontology_regression    21 регрессионный сценарий онтологии — как самопроверка сервиса (21/21)
  test_samples_reproduce      35 образцов → те же слои, нарушения, исправления и характеристики, что в эталоне
                              tests/expected_samples.json (сервер проекта, CPU); допуски — tools/reference.py
  test_web_app                сервер на свободном порту: страница без блока образцов, разбор файла, сцена онтологии,
                              шрифты из папки, последние разборы, самопроверка 21/21
  test_windows_scripts        .cmd — ASCII и CRLF; .ps1 — UTF-8 с BOM и CRLF; .sh — LF
Результаты тестов пишутся в var/test/ (очищается при каждом запуске), история разборов var/results не трогается.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "var/test"                                  # всё, что пишут тесты, — внутри папки приложения
shutil.rmtree(TEST, ignore_errors=True)
os.environ.setdefault("ION_LOCAL", str(TEST / "lib"))      # до импорта ionsvc: результаты — не в var/results
os.environ.setdefault("ION_DEVICE", "cpu")
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]

import pytest  # noqa: E402

import check_env  # noqa: E402
import reference  # noqa: E402


def test_env_matches_lock():
    assert check_env.main(smoke=False) == 0


@pytest.mark.skipif(not (ROOT.parent / "pyon/validate.py").exists(), reason="вне репозитория ion — сверять не с чем")
def test_copies_match_repo():
    import sync
    assert sync.check() == 0


def test_ontology_regression():
    from ionsvc.onto import Checker, codes
    from ionsvc.onto_cases import regression_cases
    ck, ok = Checker(), 0
    cases = regression_cases()
    for title, scene, expect_v, expect_h, expect_w in cases:
        r = ck.check(scene, keep=False)
        ok += r["hygiene_ok"] == expect_h and codes(r["violations"]) == sorted(expect_v) and \
            all(w in codes(r["warnings"]) for w in (expect_w or []))
    assert ok == len(cases) == 21
    assert ck.version == "0.3.0-prototype+5fbaacec"          # та же онтология, что в GraphDB сервиса
    assert ck.sameas_leaks() == 0


def test_samples_reproduce():
    want = json.loads((ROOT / "tests/expected_samples.json").read_text(encoding="utf-8"))["samples"]
    got = reference.run()["samples"]
    assert set(got) == set(want) and len(want) == 35
    bad = {k: d for k in want if (d := reference.diff(want[k], got[k]))}
    assert not bad, "не воспроизвелось (см. docs/04-reproducibility.md):\n" + \
        "\n".join(f"{k}: {'; '.join(v)}" for k, v in bad.items())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# Запросы к своему серверу на 127.0.0.1 — без прокси: urllib не понимает исключений вида 127.0.0.0/8 в no_proxy
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(url: str, data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with DIRECT.open(req, timeout=180) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


def _multipart(files: list[tuple[str, bytes]]) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    body = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{n}\"\r\n"
                    f"Content-Type: application/octet-stream\r\n\r\n".encode() + d + b"\r\n" for n, d in files)
    return body + f"--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def test_web_app():
    tmp_path = TEST / "web"
    tmp_path.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    env = dict(os.environ, ION_PORT=str(port), ION_OPEN_BROWSER="0", ION_LOCAL=str(tmp_path))
    log = open(tmp_path / "server.log", "wb")                          # не PIPE: непрочитанный канал останавливает сервер
    p = subprocess.Popen([sys.executable, "-m", "ionsvc"], cwd=ROOT / "app", env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}/"
    try:
        for _ in range(300):
            try:
                h = json.loads(_get(base + "api/health")[2])
                if h["ok"] and h["ontology"]["selftest"]:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            pytest.fail("сервер не поднялся за 150 с:\n" + (tmp_path / "server.log").read_text(errors="replace")[-2000:])
        st = h["ontology"]["selftest"]
        assert st["passed"] == st["total"] == 21 and st["sameas_leaks"] == 0
        assert h["device"] == "cpu" and set(h["models"]) == {"paper", "e7"} and "GraphDB" not in json.dumps(h)
        page = _get(base)[2].decode("utf-8")
        assert 'id="ion-drop"' in page and "IonPlot" in page and "fonts/fonts.css" in page
        assert "api/samples" not in page and 'id="ion-samples"' not in page and "googleapis" not in page
        assert _get(base + "fonts/fonts.css")[0] == 200
        cat = json.loads((ROOT / "samples/samples.json").read_text(encoding="utf-8"))
        f = next(x for x in cat["formats"] if x["id"] == "picture-dias")
        s = f["sessions"][0]
        body, ctype = _multipart([(x["name"], (ROOT / "samples" / f["id"] / x["name"]).read_bytes()) for x in s["files"]])
        r = json.loads(_get(base + "api/analyze", body, {"Content-Type": ctype})[2])
        rec = r["results"][0]
        assert rec["model_key"] == "e7" and rec["plot"]["echo"].startswith("data:image/png;base64,")
        assert rec["ontology"]["scene_graph"] == f"urn:scilib:ion:scene:{rec['id']}"
        code, ct, ttl = _get(base + f"api/scene/{rec['id']}.ttl")
        assert code == 200 and "turtle" in ct and b"CheckReport" in ttl
        assert _get(base + f"api/result/{rec['id']}.png")[1] == "image/png"
        assert any(x["id"] == rec["id"] for x in json.loads(_get(base + "api/recent")[2]))
        with pytest.raises(urllib.error.HTTPError):
            _get(base + "api/samples")                                   # API образцов в локальной версии нет
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()


def test_windows_scripts():
    for name in ("install.cmd", "start.cmd"):
        b = (ROOT / name).read_bytes()
        assert b.isascii() and b"\r\n" in b and b.count(b"\n") == b.count(b"\r\n"), name
    for name in ("tools/install.ps1", "tools/start.ps1"):
        b = (ROOT / name).read_bytes()
        assert b.startswith(b"\xef\xbb\xbf") and b.count(b"\n") == b.count(b"\r\n"), name
    for name in ("install.sh", "start.sh"):
        b = (ROOT / name).read_bytes()
        assert b.startswith(b"#!/usr/bin/env bash\n") and b"\r\n" not in b, name
