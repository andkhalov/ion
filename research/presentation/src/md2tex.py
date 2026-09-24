# -*- coding: utf-8 -*-
"""Перевод research/presentation/README.md в простой самодостаточный LaTeX (XeLaTeX + babel)."""
import re
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "pres_latex"
SPEC = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$"}


def esc(t: str) -> str:
    """Экранирование вне математики и моноширинного текста."""
    parts = re.split(r"(\$[^$]*\$|`[^`]*`)", t)
    res = []
    for k, p in enumerate(parts):
        if k % 2:
            if p.startswith("`"):
                res.append(r"\texttt{" + re.sub(r"[&%#_$]", lambda m: SPEC[m.group()], p[1:-1]) + "}")
            else:
                res.append(p)
        else:
            p = p.replace("\\", "").replace("|", "\\textbar{}")
            p = re.sub(r"[&%#_$]", lambda m: SPEC[m.group()], p)
            res.append(p)
    return "".join(res)


def inline(t: str) -> str:
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    links = []

    def stash(m):
        links.append((m.group(1), m.group(2)))
        return f"\x00{len(links) - 1}\x00"

    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", stash, t)      # ссылки прячем до экранирования
    t = esc(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\emph{\1}", t)
    for k, (txt, url) in enumerate(links):
        safe = url.replace("%", r"\%").replace("#", r"\#")
        t = t.replace(f"\x00{k}\x00", r"\href{" + safe + "}{" + esc(txt) + "}")
    return t


def table(rows):
    head, body = rows[0], rows[2:]
    n = len(head)
    w = f"p{{{0.94 / n:.3f}\\textwidth}}"
    o = ["\\begin{center}\\small", "\\begin{tabular}{" + w * n + "}", "\\hline"]
    o.append(" & ".join(inline(c) for c in head) + r" \\ \hline")
    for r in body:
        r = (r + [""] * n)[:n]
        o.append(" & ".join(inline(c) for c in r) + r" \\")
    o += ["\\hline", "\\end{tabular}", "\\end{center}"]
    return o


def convert(md: str, fmap: dict) -> str:
    md = re.sub(r"^---\n.*?\n---\n", "", md, count=1, flags=re.S)       # front matter
    lines, out, i = md.split("\n"), [], 0
    caption = None
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^(#{1,4}) +(.*)$", ln)
        if m:
            lvl = len(m.group(1))
            ttl = re.sub(r"^[\d.]+ ", "", m.group(2))
            if lvl == 1:
                i += 1; continue                                  # H1 = заголовок титула
            cmd = {2: "section", 3: "subsection", 4: "subsubsection"}[lvl]
            out += ["", f"\\{cmd}{{{inline(ttl)}}}", ""]; i += 1; continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", ln)
        if m:
            f = fmap.get(m.group(2))
            cap = inline(m.group(1))
            out += ["", r"\begin{figure}[H]\centering",
                    rf"\includegraphics[width=\linewidth]{{fig/{f}}}",
                    (rf"\caption*{{\small {cap}}}" if cap else ""), r"\end{figure}", ""]
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and lines[i].lstrip().startswith("*"):
                blk = []
                while i < len(lines) and lines[i].strip():
                    blk.append(lines[i].strip()); i += 1
                txt = " ".join(blk).strip()
                if txt.startswith("*") and txt.endswith("*"):
                    out[-3] = rf"\caption*{{\small \emph{{{inline(txt.strip('*'))}}}}}"
                else:
                    out += ["", inline(txt), ""]
            continue
        if ln.strip() == "$$":
            i += 1; buf = []
            while i < len(lines) and lines[i].strip() != "$$":
                buf.append(lines[i]); i += 1
            out += ["\\[", *buf, "\\]"]; i += 1; continue
        if ln.startswith("$$") and ln.rstrip().endswith("$$") and len(ln) > 4:
            out += ["\\[", ln.strip()[2:-2], "\\]"]; i += 1; continue
        if ln.startswith("$$"):
            buf = [ln[2:]]; i += 1
            while i < len(lines) and not lines[i].rstrip().endswith("$$"):
                buf.append(lines[i]); i += 1
            buf.append(lines[i].rstrip()[:-2]); i += 1
            out += ["\\[", *buf, "\\]"]; continue
        if ln.strip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            out += table(rows); continue
        if re.match(r"^\s*```", ln):
            i += 1; buf = []
            while i < len(lines) and not re.match(r"^\s*```", lines[i]):
                buf.append(lines[i]); i += 1
            out += [r"\begin{verbatim}", *buf, r"\end{verbatim}"]; i += 1; continue
        hit = next(((pat, env) for pat, env in ((r"^\s*[-*] ", "itemize"),
                                                (r"^\s*\d+\. ", "enumerate")) if re.match(pat, ln)), None)
        if hit:
            pat, env = hit
            out.append(rf"\begin{{{env}}}")
            while i < len(lines) and re.match(pat, lines[i]):
                item = [re.sub(pat, "", lines[i]).strip()]; i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() \
                        and not re.match(pat, lines[i]):
                    item.append(lines[i].strip()); i += 1      # продолжение пункта
                out.append(r"\item " + inline(" ".join(item)))
            out.append(rf"\end{{{env}}}")
            continue
        if ln.strip() == "---":
            out.append(r"\medskip"); i += 1; continue
        if not ln.strip():
            out.append(""); i += 1; continue
        par = []                                          # абзац целиком: разметка бывает многострочной
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#{1,4} |!\[|\||\s*```|\s*[-*] |\s*\d+\. |\$\$|---\s*$)", lines[i]):
            par.append(lines[i].strip()); i += 1
        if par:
            out += [inline(" ".join(par)), ""]
        else:
            out.append(inline(ln)); i += 1
    return "\n".join(out)


PREAMBLE = r"""% Собирается и pdfLaTeX (по умолчанию в Overleaf), и XeLaTeX/LuaLaTeX.
\documentclass[11pt,a4paper]{article}
\usepackage{iftex}
\ifPDFTeX
  \usepackage[T2A]{fontenc}      % кириллица без внешних шрифтов — работает везде
  \usepackage[utf8]{inputenc}
\else
  \usepackage{fontspec}
  \IfFontExistsTF{DejaVu Serif}{%
    \setmainfont{DejaVu Serif}[Scale=0.92,
      BoldFont       = DejaVu Serif Bold,
      ItalicFont     = DejaVu Serif,      ItalicFeatures     = {FakeSlant=0.2},
      BoldItalicFont = DejaVu Serif Bold, BoldItalicFeatures = {FakeSlant=0.2}]}{}
\fi
\usepackage[russian]{babel}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{float}
\usepackage[margin=2cm]{geometry}
\usepackage{caption}
\usepackage[hidelinks]{hyperref}

% символы, встречающиеся в тексте вне математики
\ifPDFTeX
  \DeclareUnicodeCharacter{2192}{$\rightarrow$}
  \DeclareUnicodeCharacter{0394}{$\Delta$}
  \DeclareUnicodeCharacter{2032}{$'$}
  \DeclareUnicodeCharacter{2212}{$-$}
  \DeclareUnicodeCharacter{00D7}{$\times$}
  \DeclareUnicodeCharacter{2264}{$\leqslant$}
  \DeclareUnicodeCharacter{2265}{$\geqslant$}
  \DeclareUnicodeCharacter{2248}{$\approx$}
  \DeclareUnicodeCharacter{00B1}{$\pm$}
  \DeclareUnicodeCharacter{00B0}{\textdegree}
  \DeclareUnicodeCharacter{2026}{\dots}
  \DeclareUnicodeCharacter{00A7}{\S}
\fi

\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\captionsetup[figure]{labelformat=empty}

\title{\textbf{Онтология интерпретации ионограмм\\ зондирования ионосферы}}
\author{А.\,П.~Халов}
\date{сентябрь 2026}

\begin{document}
\maketitle
\tableofcontents
\clearpage
"""


def copy_figures(md: str) -> dict:
    """Копирование всех рисунков в pres_latex/fig под неконфликтующими именами; gif → png."""
    out = OUT / "fig"
    out.mkdir(parents=True, exist_ok=True)
    seen, fmap = {}, {}
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", md):
        src = m.group(1)
        if src in fmap:
            continue
        f = (BASE / src).resolve()
        pref = "pic_" if src.startswith("pic/") else ""
        name = f"{pref}{Path(src).stem.replace(' ', '_')}{f.suffix.lower()}"
        while name in seen and seen[name] != f:
            name = f"{Path(name).stem}_2{Path(name).suffix}"
        seen[name] = f
        if f.suffix.lower() == ".gif":                      # graphicx не читает gif
            from PIL import Image
            name = f"{pref}{Path(src).stem}.png"
            Image.open(f).convert("RGB").save(out / name)
        else:
            shutil.copy2(f, out / name)
        fmap[src] = name
    return fmap


def main():
    md = (BASE / "README.md").read_text(encoding="utf-8")
    fmap = copy_figures(md)
    (OUT / "presentation.tex").write_text(PREAMBLE + convert(md, fmap) + "\n\\end{document}\n",
                                          encoding="utf-8")
    print(f"готово: pres_latex/presentation.tex, рисунков {len(fmap)}")


if __name__ == "__main__":
    main()
