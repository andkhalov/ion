"""check_env.py — проверка установленного окружения локальной версии (вызывается установщиком; можно запускать сам):

  Python 3.11; каждый пакет из requirements.lock (для этой системы) установлен ровно той версии; веса моделей — с
  контрольными суммами из models/README.md; онтология — все файлы на месте. С ключом --smoke — ещё загрузка обеих
  сетей на CPU и версия онтологии (как на странице). Код возврата 1 — что-то не так (что именно — в выводе).
"""
from __future__ import annotations

import hashlib
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"models/paper_lognorm_r1.pt": "1f1fe464b114432d7ed885697f3f77ba",
          "models/e7_u_lognorm_ep15.pt": "fa4e419a14b3032517bdd2bdf85a61c9"}
ONTOLOGY = ["iono-core.ttl", "iono-char.ttl", "iono-quality.ttl", "iono-observation.ttl", "iono-phenomena.ttl",
            "iono-es.ttl", "iono-shapes-hygiene.ttl", "iono-shapes.ttl", "iono-shapes-ext.ttl", "iono-shapes-quality.ttl",
            "iono-shapes-vs.ttl", "iono-shapes-ob.ttl"]


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_pins() -> dict[str, str]:
    """Пакеты requirements.lock для этой системы (маркеры PEP 508 вычисляются здесь) → версия."""
    from packaging.markers import Marker
    text = re.sub(r"^#.*\n", "", (ROOT / "requirements.lock").read_text(encoding="utf-8"), flags=re.M)
    pins = {}
    for block in re.split(r"\n(?=\S)", text):
        head = block.split("\\")[0].strip()
        if not head:
            continue
        req, _, marker = head.partition(";")
        if marker.strip() and not Marker(marker.strip()).evaluate():
            continue
        req = req.strip()
        if " @ " in req:                                              # torch: прямая ссылка на колесо
            name, url = req.split(" @ ")
            ver = url.rsplit("/", 1)[-1].replace("%2B", "+").split("-")[1]
        else:
            name, ver = req.split("==")
        pins[norm(name)] = ver.strip()
    return pins


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(smoke: bool) -> int:
    bad = []
    if sys.version_info[:2] != (3, 11):
        bad.append(f"Python {sys.version.split()[0]} вместо 3.11")
    pins = lock_pins()
    for name, ver in sorted(pins.items()):
        try:
            got = metadata.version(name)
        except metadata.PackageNotFoundError:
            bad.append(f"нет пакета {name}=={ver}")
            continue
        if got != ver:
            bad.append(f"{name}: установлен {got}, в lock {ver}")
    for rel, want in MODELS.items():
        p = ROOT / rel
        if not p.exists():
            bad.append(f"нет весов {rel}")
        elif md5(p) != want:
            bad.append(f"веса {rel}: md5 {md5(p)} вместо {want}")
    missing = [f for f in ONTOLOGY if not (ROOT / "app/pyonto" / f).exists()]
    if missing:
        bad.append(f"нет файлов онтологии: {missing}")
    print(f"Python {sys.version.split()[0]}; пакетов по lock: {len(pins)}; torch {pins.get('torch')}; "
          f"модели: {len(MODELS)}; онтология: {len(ONTOLOGY) - len(missing)} файлов")
    if smoke and not bad:
        sys.path.insert(0, str(ROOT / "app"))
        from ionsvc import config
        from ionsvc.onto import onto_version
        from ionsvc.pipeline import Engine
        for key, w in [("paper", config.WEIGHTS)] + [(k, v[0]) for k, v in config.MODELS.items()]:
            e = Engine(w, device="cpu", ontology=False)
            print(f"  сеть {key}: эпоха {e.epoch}, устройство {e.dev}")
        print(f"  онтология {onto_version()}")
    for b in bad:
        print("  НЕ ТАК:", b)
    print("окружение в порядке" if not bad else "окружение НЕ в порядке — см. README.md, «Если не получилось»")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--smoke" in sys.argv))
