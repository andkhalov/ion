"""fetch_fonts.py — шрифты страницы в папку приложения (без обращения к Google Fonts при работе).

Те же семейства и начертания, что у scilibai.ru: Inter 400–700, Source Serif 4 400/600, JetBrains Mono 400/600
(лицензия SIL Open Font License 1.1 — тексты лицензий кладутся рядом). Наборы символов: латиница, кириллица,
греческий (Δ в таблицах). Вывод: app/ionsvc/static/fonts/{fonts.css, *.woff2, OFL-*.txt}. Запуск один раз при
сборке (нужен интернет): python standalone/tools/fetch_fonts.py
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "app/ionsvc/static/fonts"
CSS = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@400;600"
       "&family=JetBrains+Mono:wght@400;600&display=swap")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
KEEP = {"latin", "latin-ext", "cyrillic", "cyrillic-ext", "greek"}
LICENSES = {"Inter": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/OFL.txt",
            "SourceSerif4": "https://raw.githubusercontent.com/google/fonts/main/ofl/sourceserif4/OFL.txt",
            "JetBrainsMono": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/OFL.txt"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
        return r.read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    css = get(CSS).decode()
    blocks = re.findall(r"/\* ([a-z-]+) \*/\s*(@font-face \{.*?\})", css, flags=re.S)
    out, files = ["/* Шрифты страницы (SIL OFL 1.1, тексты лицензий — OFL-*.txt); собрано tools/fetch_fonts.py. */"], {}
    for subset, block in blocks:
        if subset not in KEEP:
            continue
        fam = re.search(r"font-family: '([^']+)'", block).group(1)
        url = re.search(r"url\((https://[^)]+\.woff2)\)", block).group(1)
        if url not in files:
            data = get(url)
            name = f"{fam.replace(' ', '')}-{subset}-{hashlib.md5(data).hexdigest()[:8]}.woff2"
            (OUT / name).write_bytes(data)
            files[url] = name
        out.append(f"/* {subset} */\n" + block.replace(url, files[url]))
    (OUT / "fonts.css").write_text("\n".join(out) + "\n", encoding="utf-8")
    for fam, url in LICENSES.items():
        (OUT / f"OFL-{fam}.txt").write_bytes(get(url))
    print(f"файлов шрифтов: {len(files)}, блоков @font-face: {len(out) - 1} → {OUT}")


if __name__ == "__main__":
    main()
