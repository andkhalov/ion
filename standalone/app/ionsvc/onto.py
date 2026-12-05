"""onto.py — проверка сцен онтологией в процессе (локальная версия; в сервисе — GraphDB + pyshacl).

Эталон — тот же, что у статьи и сервиса: pyon.validate.validate_scene. Стадии и вердикт:
  гигиена до замыкания (pyshacl) → замыкание OWL 2 RL (owlrl) → гигиена → содержательные формы SHACL (pyshacl);
  вердикт — по sh:Violation; предупреждения (sh:Warning) не отбраковывают.
Сервис считает замыкание в GraphDB (ruleset owl2-rl) и проверяет те же формы тем же pyshacl; совпадение двух путей
установлено поэлементно — 21/21 регрессионных сценариев и 1989/1989 сцен этапа E2 (репозиторий ion:
service/docs/02-ontology.md, `python -m ionsvc.onto parity`). Здесь замыкание считает owlrl, GraphDB не нужна.

Как в сервисе: ресурсы сцены переименовываются в urn:scilib:ion:s:<id>:… (тексты нарушений совпадают), версия
онтологии = owl:versionInfo + md5 файлов словаря и форм. Вместо именованных графов GraphDB сцена и отчёт проверки
пишутся в var/scenes/<id>.ttl (если KEEP_SCENES).
"""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
from datetime import datetime, timezone

import owlrl
from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import OWL, XSD

from ionsvc import config
from pyon import validate as vd

NS = "urn:scilib:ion:"
SCENE_NS = NS + "s:"
META = Namespace(NS + "meta#")
IONO = vd.IONO
SCENES = config.LOCAL / "scenes"


def onto_version() -> str:
    """Версия онтологии = owl:versionInfo + md5 файлов словаря и форм (8 знаков) — как в сервисе."""
    files = vd.VOCAB_FILES + vd.HYGIENE_FILES + vd.MAIN_SHAPE_FILES
    h = hashlib.md5(b"".join((config.PYONTO / f).read_bytes() for f in files)).hexdigest()[:8]
    v = Graph().parse(config.PYONTO / "iono-core.ttl").value(URIRef(str(IONO)[:-1]), URIRef("http://www.w3.org/2002/07/owl#versionInfo"))
    return f"{v or 'unknown'}+{h}"


def _rename(scene: Graph, sid: str, vocab: Graph) -> Graph:
    """Ресурсы, порождённые сценой (её субъекты вне словаря), → urn:scilib:ion:s:<sid>:<имя> (как в сервисе)."""
    own = {s for s in scene.subjects() if isinstance(s, URIRef) and (s, None, None) not in vocab}
    ren = {s: URIRef(f"{SCENE_NS}{sid}:{str(s).rsplit('#', 1)[-1]}") for s in own}
    out = Graph()
    for s, p, o in scene:
        out.add((ren.get(s, s), p, ren.get(o, o) if isinstance(o, URIRef) else o))
    return out


class Checker:
    """Проверка сцен онтологией pyonto/ в процессе. Один экземпляр на приложение (общий для обеих сетей)."""

    def __init__(self):
        self.version = onto_version()
        self.vocab = vd.load_vocabulary()
        self._io = threading.Lock()
        self._leaks: int | None = None

    def check(self, scene: Graph, sid: str | None = None, keep: bool = config.KEEP_SCENES,
              meta: dict | None = None) -> dict:
        """Сцена → {hygiene_ok, hygiene, violations, warnings, scene_iri, version, ms} — поля как в сервисе."""
        t0 = time.perf_counter()
        sid = sid or uuid.uuid4().hex[:16]
        g = _rename(scene, sid, self.vocab)
        r = vd.validate_scene(g, self.vocab, verbose=False)
        res = {"hygiene_ok": r["hygiene_ok"], "hygiene": list(r["hygiene"].get("Violation", [])),
               "violations": list(r["violations"]), "warnings": list(r["warnings"]),
               "scene_iri": None, "version": self.version}
        if res["hygiene_ok"] and keep:
            res["scene_iri"] = f"{NS}scene:{sid}"
            self._save(sid, g, res, meta or {})
        res["ms"] = {"total": round(1e3 * (time.perf_counter() - t0), 1)}
        return res

    def _report(self, sid: str, res: dict, meta: dict) -> Graph:
        r, g = URIRef(f"{NS}report:{sid}"), Graph()
        g.add((r, RDF.type, META.CheckReport))
        g.add((r, META.scene, URIRef(f"{NS}scene:{sid}")))
        g.add((r, META.ontologyVersion, Literal(self.version)))
        g.add((r, META.conforms, Literal(not res["violations"])))
        g.add((r, META.checkedAt, Literal(datetime.now(timezone.utc).isoformat(timespec="seconds"), datatype=XSD.dateTime)))
        for m in sorted(set(res["violations"])):
            g.add((r, META.violation, Literal(m)))
        for m in sorted(set(res["warnings"])):
            g.add((r, META.warning, Literal(m)))
        for k, v in meta.items():
            g.add((r, META[k], Literal(v)))
        return g

    def _save(self, sid: str, scene: Graph, res: dict, meta: dict):
        """Сцена (после переименования, без замыкания) и отчёт проверки → var/scenes/<sid>.ttl."""
        g = scene + self._report(sid, res, meta)
        g.bind("iono", IONO)
        g.bind("meta", META)
        with self._io:
            SCENES.mkdir(parents=True, exist_ok=True)
            g.serialize(SCENES / f"{sid}.ttl", format="turtle")

    def annotate(self, sid: str, **kv):
        """Дописать в отчёт сцены поля (например, применённое исправление)."""
        p = SCENES / f"{sid}.ttl"
        if not p.exists():
            return
        with self._io:
            g = Graph().parse(p)
            r = URIRef(f"{NS}report:{sid}")
            for k, v in kv.items():
                g.add((r, META[k], Literal(v)))
            g.serialize(p, format="turtle")

    def sameas_leaks(self) -> int:
        """Склейки различных ресурсов через owl:sameAs в замыкании словаря (в сервисе — во всём графе GraphDB;
        здесь сцены проверяются по отдельности и словарь ими не отравляется — проверяется сам словарь)."""
        if self._leaks is None:
            g = Graph() + self.vocab
            owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(g)
            self._leaks = sum(1 for a, b in g.subject_objects(OWL.sameAs)
                              if a != b and isinstance(a, URIRef) and isinstance(b, URIRef))
        return self._leaks


def codes(msgs) -> list[str]:
    return sorted({m.split(":")[0] for m in msgs})
