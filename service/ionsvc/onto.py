"""onto.py — онтология интерпретации ионограмм в GraphDB (репозиторий scilib_ion) и проверка сцен.

Кто что делает (обоснование и проверка совпадения с эталоном — docs/02-ontology.md):
  * GraphDB хранит словарь (TBox, pyonto), формы SHACL и сцены анализов и выполняет логический
    вывод OWL 2 RL (ruleset owl2-rl, sameAs включён) — замыкание сцены считается при её записи;
  * формы (в том числе SHACL-SPARQL) проверяет pyshacl по замыканию сцены, взятому из GraphDB:
    встроенная SHACL-проверка GraphDB не видит выведенных утверждений, а формам они нужны
    (reflectsFromLayer выводится цепочкой свойств, VerticalIonogram — из сеанса).
Стадии и вердикт — как в эталоне статьи pyon.validate.validate_scene:
  гигиена до замыкания → замыкание → гигиена → содержательные формы; вердикт по sh:Violation.

Изоляция сцен: ресурсы сцены переименовываются в urn:scilib:ion:s:<id>:… (словарь — в iono#),
замыкание сцены берётся только по её ресурсам, замыкание словаря — без ресурсов сцен.

CLI (из service/):  python -m ionsvc.onto load    — загрузить/обновить словарь и формы
                    python -m ionsvc.onto status  — версия, графы, проверка на склейки sameAs
                    python -m ionsvc.onto parity  — 18 сценариев: эталон pyon.validate vs GraphDB
"""
from __future__ import annotations

import hashlib
import sys
import time
import uuid
from datetime import datetime, timezone
from urllib.parse import quote

import pyshacl
import requests
from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import XSD

from ionsvc import config
from pyon import validate as vd

NS = "urn:scilib:ion:"
SCENE_NS = NS + "s:"
G_META = URIRef(NS + "meta")
META = Namespace(NS + "meta#")
IONO = vd.IONO


def onto_version() -> str:
    """Версия онтологии = owl:versionInfo + md5 файлов словаря и форм (8 знаков)."""
    files = vd.VOCAB_FILES + vd.HYGIENE_FILES + vd.MAIN_SHAPE_FILES
    h = hashlib.md5(b"".join((config.PYONTO / f).read_bytes() for f in files)).hexdigest()[:8]
    v = Graph().parse(config.PYONTO / "iono-core.ttl").value(URIRef(str(IONO)[:-1]), URIRef("http://www.w3.org/2002/07/owl#versionInfo"))
    return f"{v or 'unknown'}+{h}"


def graph_iris(ver: str) -> dict[str, URIRef]:
    return {k: URIRef(f"{NS}{k}:{ver}") for k in ("onto", "shapes-hygiene", "shapes-main")}


class GraphDB:
    """Тонкий клиент RDF4J-протокола GraphDB (только нужные вызовы)."""

    def __init__(self, url: str = config.GRAPHDB, repo: str = config.REPO):
        self.base = f"{url.rstrip('/')}/repositories/{repo}"
        self.http = requests.Session()

    def _call(self, method: str, url: str, tries: int = 3, **kw) -> requests.Response:
        """Запрос с повтором при обрыве соединения: сервер закрывает простаивающие keep-alive соединения, а при
        перезапуске GraphDB рвёт все (инцидент 2026-12-04). Все вызовы клиента идемпотентны (PUT/DELETE, запросы;
        POST добавляет множество утверждений — повтор его не меняет)."""
        for k in range(tries):
            try:
                return self.http.request(method, url, **kw)
            except requests.ConnectionError:
                if k == tries - 1:
                    raise
                self.http.close()
                time.sleep(1.0 + k)

    def _q(self, q: str, accept: str) -> requests.Response:
        r = self._call("POST", self.base, data={"query": q, "infer": "true"}, headers={"Accept": accept}, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"GraphDB {r.status_code}: {r.text[:300]}")
        return r

    def select(self, q: str) -> list[dict]:
        js = self._q(q, "application/sparql-results+json").json()
        return [{k: v["value"] for k, v in b.items()} for b in js["results"]["bindings"]]

    def ask(self, q: str) -> bool:
        return bool(self._q(q, "application/sparql-results+json").json()["boolean"])

    def construct(self, q: str) -> Graph:
        return Graph().parse(data=self._q(q, "application/n-triples").text, format="nt")

    def put_graph(self, ctx: URIRef, g: Graph):
        r = self._call("PUT", f"{self.base}/rdf-graphs/service?graph={quote(str(ctx), safe='')}",
                          data=g.serialize(format="nt", encoding="utf-8"),
                          headers={"Content-Type": "application/n-triples"}, timeout=300)
        if r.status_code not in (200, 201, 204):
            raise RuntimeError(f"GraphDB PUT {ctx}: {r.status_code} {r.text[:300]}")

    def add_graph(self, ctx: URIRef, g: Graph):
        """Дописать утверждения в граф (POST протокола Graph Store; PUT — заменяет)."""
        r = self._call("POST", f"{self.base}/rdf-graphs/service?graph={quote(str(ctx), safe='')}",
                           data=g.serialize(format="nt", encoding="utf-8"),
                           headers={"Content-Type": "application/n-triples"}, timeout=120)
        if r.status_code not in (200, 201, 204):
            raise RuntimeError(f"GraphDB POST {ctx}: {r.status_code} {r.text[:300]}")

    def drop_graph(self, ctx: URIRef):
        r = self._call("DELETE", f"{self.base}/rdf-graphs/service?graph={quote(str(ctx), safe='')}", timeout=120)
        if r.status_code not in (200, 204, 404):
            raise RuntimeError(f"GraphDB DELETE {ctx}: {r.status_code} {r.text[:300]}")

    def size(self) -> int:
        return int(self._call("GET", f"{self.base}/size", timeout=30).text)


def current_version(db: GraphDB) -> str | None:
    rows = db.select(f"SELECT ?v WHERE {{ GRAPH <{G_META}> {{ <{META.current}> <{META.version}> ?v }} }}")
    return rows[0]["v"] if rows else None


def load(db: GraphDB | None = None, force: bool = False) -> str:
    """Словарь и формы из pyonto → GraphDB. Прежняя версия словаря удаляется: два TBox в одном
    репозитории с выводом смешали бы аксиомы."""
    db = db or GraphDB()
    ver, old = onto_version(), current_version(db)
    if old == ver and not force:
        return ver
    if old and old != ver:
        for ctx in graph_iris(old).values():
            db.drop_graph(ctx)
    gi = graph_iris(ver)
    db.put_graph(gi["onto"], vd.load_vocabulary())
    db.put_graph(gi["shapes-hygiene"], vd._shapes("hygiene"))
    db.put_graph(gi["shapes-main"], vd._shapes("main"))
    m = Graph()
    now = Literal(datetime.now(timezone.utc).isoformat(timespec="seconds"), datatype=XSD.dateTime)
    m.add((META.current, META.version, Literal(ver)))
    m.add((META.current, META.loadedAt, now))
    for k, ctx in gi.items():
        m.add((META.current, META[k], ctx))
    db.put_graph(G_META, m)
    return ver


def _rename(scene: Graph, sid: str, vocab: Graph) -> Graph:
    """Ресурсы, порождённые сценой (её субъекты вне словаря), → urn:scilib:ion:s:<sid>:<имя>."""
    own = {s for s in scene.subjects() if isinstance(s, URIRef) and (s, None, None) not in vocab}
    ren = {s: URIRef(f"{SCENE_NS}{sid}:{str(s).rsplit('#', 1)[-1]}") for s in own}
    out = Graph()
    for s, p, o in scene:
        out.add((ren.get(s, s), p, ren.get(o, o) if isinstance(o, URIRef) else o))
    return out


class Checker:
    """Проверка сцен онтологией из GraphDB. Один экземпляр на процесс сервиса."""

    def __init__(self, db: GraphDB | None = None):
        self.db = db or GraphDB()
        self.version = load(self.db)
        gi = graph_iris(self.version)
        self.vocab = self.db.construct(f"CONSTRUCT {{ ?s ?p ?o }} WHERE {{ GRAPH <{gi['onto']}> {{ ?s ?p ?o }} }}")
        # замыкание словаря без ресурсов сцен (выведенное о словаре — из GraphDB)
        self.vocab_closure = self.db.construct(
            f"CONSTRUCT {{ ?s ?p ?o }} WHERE {{ {{ SELECT DISTINCT ?s WHERE {{ GRAPH <{gi['onto']}> {{ ?s ?x ?y }} }} }} "
            f"?s ?p ?o . FILTER(!isIRI(?o) || !STRSTARTS(STR(?o), \"{SCENE_NS}\")) }}")
        self.hygiene = self.db.construct(f"CONSTRUCT {{ ?s ?p ?o }} WHERE {{ GRAPH <{gi['shapes-hygiene']}> {{ ?s ?p ?o }} }}")
        self.main = self.db.construct(f"CONSTRUCT {{ ?s ?p ?o }} WHERE {{ GRAPH <{gi['shapes-main']}> {{ ?s ?p ?o }} }}")

    def scene_closure(self, ctx: URIRef) -> Graph:
        return self.db.construct(
            f"CONSTRUCT {{ ?s ?p ?o }} WHERE {{ {{ SELECT DISTINCT ?r WHERE {{ GRAPH <{ctx}> {{ ?r ?x ?y }} }} }} "
            f"{{ ?r ?p ?o BIND(?r AS ?s) }} UNION {{ ?s ?p ?r BIND(?r AS ?o) }} }}")

    def check(self, scene: Graph, sid: str | None = None, keep: bool = config.KEEP_SCENES,
              meta: dict | None = None) -> dict:
        """Сцена → {hygiene_ok, violations, warnings, codes, scene_iri, ms}. Сцена (и отчёт)
        остаются в GraphDB при keep=True и пройденной гигиене."""
        t0 = time.perf_counter()
        sid = sid or uuid.uuid4().hex[:16]
        g = _rename(scene, sid, self.vocab)
        _, rep_a, _ = pyshacl.validate(data_graph=g + self.vocab, shacl_graph=self.hygiene,
                                       inference="none", advanced=True)
        ra = vd._results(rep_a)
        res = {"hygiene_ok": not ra["Violation"], "hygiene": ra["Violation"], "violations": [],
               "warnings": [], "scene_iri": None, "version": self.version}
        if ra["Violation"]:
            res["ms"] = round(1e3 * (time.perf_counter() - t0), 1)
            return res
        ctx = URIRef(f"{NS}scene:{sid}")
        self.db.put_graph(ctx, g)
        t1 = time.perf_counter()
        data = self.vocab_closure + self.scene_closure(ctx)
        t2 = time.perf_counter()
        _, rep_b, _ = pyshacl.validate(data_graph=data, shacl_graph=self.hygiene, inference="none", advanced=True)
        _, rep_c, _ = pyshacl.validate(data_graph=data, shacl_graph=self.main, inference="none", advanced=True)
        rb, rc = vd._results(rep_b), vd._results(rep_c)
        res["violations"] = rc["Violation"] + rb["Violation"]
        res["warnings"] = rc["Warning"] + rb["Warning"]
        if keep:
            res["scene_iri"] = str(ctx)
            self._report(sid, res, meta or {})
        else:
            self.db.drop_graph(ctx)
        t3 = time.perf_counter()
        res["ms"] = {"total": round(1e3 * (t3 - t0), 1), "graphdb_write_and_infer": round(1e3 * (t1 - t0), 1),
                     "closure_fetch": round(1e3 * (t2 - t1), 1), "shacl": round(1e3 * (t3 - t2), 1)}
        return res

    def _report(self, sid: str, res: dict, meta: dict):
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
        self.db.put_graph(URIRef(f"{NS}report:{sid}"), g)

    def annotate(self, sid: str, **kv):
        """Дописать в отчёт сцены поля (например, применённое исправление)."""
        r, g = URIRef(f"{NS}report:{sid}"), Graph()
        for k, v in kv.items():
            g.add((r, META[k], Literal(v)))
        self.db.add_graph(r, g)

    def sameas_leaks(self) -> int:
        """Склейки различных ресурсов через owl:sameAs (признак ошибочной сцены, отравляющей словарь)."""
        rows = self.db.select("SELECT (COUNT(*) AS ?n) WHERE { ?a <http://www.w3.org/2002/07/owl#sameAs> ?b . "
                              "FILTER(?a != ?b && isIRI(?a) && isIRI(?b)) }")
        return int(rows[0]["n"])


def codes(msgs) -> list[str]:
    return sorted({m.split(":")[0] for m in msgs})


def _parity():
    from ionsvc.onto_cases import regression_cases
    ck = Checker()
    vocab = vd.load_vocabulary()
    ok = 0
    cases = regression_cases()
    for title, scene, expect_v, expect_h, expect_w in cases:
        ref = vd.validate_scene(scene, vocab, verbose=False)
        got = ck.check(scene, keep=False)
        same = (ref["hygiene_ok"] == got["hygiene_ok"] and codes(ref["violations"]) == codes(got["violations"])
                and codes(ref["warnings"]) == codes(got["warnings"]))
        exp = got["hygiene_ok"] == expect_h and codes(got["violations"]) == sorted(expect_v) and \
            all(w in codes(got["warnings"]) for w in (expect_w or []))
        ok += same and exp
        print(f"{'PASS' if same and exp else 'FAIL'}  {title:55s} эталон {codes(ref['violations'])}{codes(ref['warnings'])}"
              f"  GraphDB {codes(got['violations'])}{codes(got['warnings'])}  {got['ms']}")
    print(f"\nсовпадение с эталоном pyon.validate и с ожиданием: {ok}/{len(cases)}; онтология {ck.version}")
    return ok == len(cases)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "load":
        print("версия", load(force="--force" in sys.argv))
    elif cmd == "status":
        db = GraphDB()
        print("версия в GraphDB:", current_version(db), "| в pyonto:", onto_version(), "| триплетов:", db.size())
        print("склеек sameAs:", Checker(db).sameas_leaks())
    elif cmd == "parity":
        sys.exit(0 if _parity() else 1)
