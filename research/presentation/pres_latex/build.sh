#!/usr/bin/env bash
# Сборка PDF. Работает и pdfLaTeX (движок Overleaf по умолчанию), и XeLaTeX.
cd "$(dirname "$0")" || exit 1
TEX=${1:-pdflatex}
$TEX -interaction=nonstopmode presentation.tex > /dev/null 2>&1
$TEX -interaction=nonstopmode presentation.tex > /dev/null 2>&1   # второй проход — оглавление
rm -f *.aux *.log *.out *.toc
[ -f presentation.pdf ] && echo "готово: presentation.pdf ($(stat -c%s presentation.pdf) байт)" \
                        || echo "сборка не удалась"
