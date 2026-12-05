"""sync.py — сборка замкнутой папки standalone/ из исходников репозитория ion и проверка копий.

Запуск (из корня репозитория или из standalone/, любым Python ≥ 3.9 без сторонних пакетов):
  python standalone/tools/sync.py check   — сравнить копии с исходниками байт в байт (код возврата 1 при расхождении)
  python standalone/tools/sync.py sync    — скопировать заново всё, что берётся из репозитория

Копии (байт в байт, правятся только в исходниках): модули pyon, шаблоны цифр pyon/data, онтология pyonto (*.ttl,
каталог), неизменяемые модули сервиса service/ionsvc, рисунок ionplot.js, справочник станций, образцы
service/samples (данные и опись samples.json), веса моделей. Производные (страница сервиса с заданными правками,
derived()): static/app.html — без блока образцов, сцены онтологии — файлы; static/shell.html — шрифты из папки
приложения; samples/README.md. Свои файлы локальной версии перечислены в OWN — они отличаются от сервиса
намеренно (пути, онтология без GraphDB, запуск без входа и токена).
Весов и части образцов может не быть вне сервера, где они собирались: недоступный источник — пропуск, не ошибка.
"""
from __future__ import annotations

import filecmp
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent            # standalone/
REPO = HERE.parent                                        # корень репозитория ion

PYON = ["canon", "digi_formats", "gates", "models", "oblique_synth", "parus", "pictures", "scaler", "validate"]
IONSVC = ["__init__", "formats", "lowell", "parus", "picture", "pipeline", "plotdata", "render", "service", "onto_cases"]
WEIGHTS = [("local/runs_archive/round1/E1/lognorm/weights.pt", "models/paper_lognorm_r1.pt"),
           ("service/local/models/e7_u_lognorm_ep15.pt", "models/e7_u_lognorm_ep15.pt")]

OWN = ["app/pyon/__init__.py", "app/ionsvc/config.py", "app/ionsvc/onto.py", "app/ionsvc/app.py",
       "app/ionsvc/__main__.py", "app/ionsvc/static/fonts/fonts.css"]


def _sub(t: str, old: str, new: str, count: int = 1) -> str:
    """Замена фрагмента страницы сервиса; если фрагмента нет (страница сервиса изменилась) — ошибка сборки."""
    assert t.count(old) == count, f"фрагмент страницы сервиса не найден или неоднозначен: {old[:70]!r}"
    return t.replace(old, new)


def _cut(t: str, start: str, end: str, keep_end: bool = True) -> str:
    """Вырезать блок от строки start до строки end (end остаётся, если keep_end)."""
    i = t.index(start)
    j = t.index(end, i)
    return t[:i] + (t[j:] if keep_end else t[j + len(end):])


def ui_app() -> str:
    """static/app.html локальной версии = страница сервиса без блока образцов; онтология — в процессе."""
    import re
    t = (REPO / "service/ionsvc/static/app.html").read_text(encoding="utf-8")
    css = re.compile(r"^\.ion-app \.ion-(samples\{|tabs\{|tab[{:.]|fmt-desc\{|sample[{_ ]|zip\{).*\n", re.M)
    assert len(css.findall(t)) == 15, "стили блока образцов в странице сервиса изменились"
    t = css.sub("", t)
    t = _sub(t, "/* верх: загрузка и образцы */", "/* верх: загрузка (локальная версия: блока образцов нет — папка samples/) */")
    t = _sub(t, ".ion-app .ion-top{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:24px;align-items:start}",
             ".ion-app .ion-top{display:grid;grid-template-columns:1fr;gap:24px;align-items:start}")
    t = _cut(t, '  <section class="ion-samples"', "  </section>\n", keep_end=False)
    t = _sub(t, "Можно сразу несколько сеансов, папку образцов или zip-архив.",
             "Можно сразу несколько сеансов, папку образцов (samples/ рядом с программой) или zip-архив.")
    t = _sub(t, "Разборы всех пользователей сервиса; строка открывает результат.",
             "Разборы на этом компьютере (папка var/results); строка открывает результат.")
    t = re.sub(r"  const TAB_RU = \{.*?\};\n", "", t, count=1, flags=re.S)
    t = _cut(t, "  // ── образцы ", "  // ── последние разборы ")
    t = _sub(t, "health(); loadSamples(); loadRecent();", "health(); loadRecent();")
    t = _sub(t, 'o.scene_graph ? h("li", {}, "сцена в GraphDB: ", h("code", { text: o.scene_graph })) : null,',
             'o.scene_graph ? h("li", {}, "сцена онтологии и отчёт проверки: ", h("a", { href: `api/scene/${r.id}.ttl`, '
             'download: `scene-${r.id}.ttl`, text: `scene-${r.id}.ttl` }), " (Turtle; var/scenes)") : null,')
    t = _sub(t, "`Граф онтологии и сцен разборов — GraphDB, ${hh.ontology.repository}. ",
             "`Онтология проверяется на этом компьютере (${hh.ontology.engine}), без GraphDB; сцены разборов — папка var/scenes. ")
    t = _sub(t, 'text: "сервис недоступен"', 'text: "приложение не отвечает — запустите start заново"')
    for gone in ("api/samples", "loadSamples", "ion-sample", "TAB_RU", "GraphDB, ${"):
        assert gone not in t, f"в локальной странице остался след блока образцов или GraphDB: {gone}"
    return t


def ui_shell() -> str:
    """static/shell.html локальной версии = страница модуля сервиса; шрифты — из папки приложения."""
    t = (REPO / "service/ionsvc/static/shell.html").read_text(encoding="utf-8")
    t = _sub(t, "<title>Ионограммы · SciLib</title>", "<title>Ионограммы · SciLib (локально)</title>")
    t = _cut(t, '<link rel="preconnect" href="https://fonts.googleapis.com">', "<style>")
    t = _sub(t, "<style>", '<link href="fonts/fonts.css" rel="stylesheet">\n<style>')
    t = _sub(t, "/* Страница модуля без сайта (127.0.0.1:8506): та же палитра и типографика, что у scilibai.ru (main.css). */",
             "/* Локальная версия: та же палитра и типографика, что у scilibai.ru (main.css); шрифты — static/fonts. */")
    t = _sub(t, "модуль сервиса ионограмм — страница без сайта (127.0.0.1)",
             "локальная версия сервиса ионограмм — работает на этом компьютере (127.0.0.1)")
    t = _sub(t, "Лаборатория · сервис", "Лаборатория · локальная версия")
    assert "googleapis" not in t and "gstatic" not in t
    return t


def derived() -> dict[str, str]:
    """Файлы, собираемые из исходников сервиса с заданными правками (не копии и не свои)."""
    out = {"app/ionsvc/static/app.html": ui_app(), "app/ionsvc/static/shell.html": ui_shell()}
    if (REPO / "service/samples/README.md").exists():
        out["samples/README.md"] = samples_readme()
    return out


def copies() -> list[tuple[Path, Path]]:
    out = [(REPO / f"pyon/{m}.py", HERE / f"app/pyon/{m}.py") for m in PYON]
    out += [(p, HERE / "app/pyon/data" / p.name) for p in sorted((REPO / "pyon/data").glob("*.npz"))]
    out += [(p, HERE / "app/pyonto" / p.name) for p in sorted((REPO / "pyonto").iterdir())
            if p.is_file() and p.suffix in (".ttl", ".xml")]
    out += [(REPO / f"service/ionsvc/{m}.py", HERE / f"app/ionsvc/{m}.py") for m in IONSVC]
    out += [(REPO / "service/ionsvc/data/stations.json", HERE / "app/ionsvc/data/stations.json"),
            (REPO / "service/ionsvc/static/ionplot.js", HERE / "app/ionsvc/static/ionplot.js")]
    smp = REPO / "service/samples"
    out += [(p, HERE / "samples" / p.relative_to(smp)) for p in sorted(smp.rglob("*"))
            if p.is_file() and p.name not in ("README.md", ".gitattributes", ".gitignore")]
    out += [(REPO / a, HERE / b) for a, b in WEIGHTS]
    return out


def samples_readme() -> str:
    """README образцов: опись сервиса с правкой ссылок и абзаца «как пользоваться» под локальную версию."""
    t = (REPO / "service/samples/README.md").read_text(encoding="utf-8")
    head, body = t.split("\n---\n", 1)
    front = ("---\ntype: reference\nstatus: active\nlinks:\n  - ../README.md\n  - ../docs/01-method.md\n"
             "  - ../docs/03-quality.md\n---\n")
    old_use = body[body.index("**Как пользоваться.**"):body.index("\n\n", body.index("**Как пользоваться.**"))]
    new_use = ("**Как пользоваться.** Запустите приложение (`start.cmd` или `./start.sh`) и перетащите на страницу файлы "
               "одного сеанса, всю папку формата или zip — приложение сгруппирует файлы по общему корню имени и покажет "
               "расхождение с эталоном. Блока образцов на локальной странице нет: файлы берутся из этой папки.")
    body = body.replace(old_use, new_use)
    body = body.replace("# Образцы входов сервиса ионограмм", "# Образцы входов (локальная версия)")
    body = body.replace("который принимает сервис (`ionsvc.formats`)", "который принимает приложение (`ionsvc.formats`)")
    body = body.replace("(картинки и «Парус-А», [отчёт E7](../../research/10-finetune-report.md))",
                        "(картинки и «Парус-А», [качество](../docs/03-quality.md))")
    body = body.replace("иначе сервис не сопоставит их", "иначе приложение не сопоставит их")
    body = body.replace(": `python -m ionsvc.samples build` (из `service/`).",
                        " — в репозитории ion (`service/samples`), сюда скопированы `tools/sync.py`.")
    assert head.startswith("---") and "**Как пользоваться.** Запустите" in body
    return front + body


def check() -> int:
    bad, skipped, n = [], [], 0
    for src, dst in copies():
        if not src.exists():
            skipped.append(str(src.relative_to(REPO)))
            continue
        n += 1
        if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
            bad.append(str(dst.relative_to(HERE)))
    for rel, text in derived().items():
        n += 1
        p = HERE / rel
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            bad.append(rel)
    missing_own = [f for f in OWN if not (HERE / f).exists()]
    print(f"копий проверено: {n}; расходятся: {len(bad)}; источник недоступен: {len(skipped)}; "
          f"своих файлов: {len(OWN) - len(missing_own)}/{len(OWN)}")
    for b in bad:
        print("  РАСХОДИТСЯ", b)
    for s in skipped:
        print("  нет источника", s)
    for m in missing_own:
        print("  НЕТ СВОЕГО ФАЙЛА", m)
    return 1 if bad or missing_own else 0


def sync() -> int:
    n = 0
    for src, dst in copies():
        if not src.exists():
            print("  нет источника, пропуск:", src.relative_to(REPO))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
            shutil.copy2(src, dst)
            n += 1
    for rel, text in derived().items():
        p = HERE / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            p.write_text(text, encoding="utf-8")
            n += 1
    print(f"обновлено файлов: {n}")
    return check()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    sys.exit({"check": check, "sync": sync}[cmd]())
