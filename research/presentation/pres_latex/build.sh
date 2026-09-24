#!/usr/bin/env bash
# Сборка PDF. Требуется XeLaTeX (кириллица) и шрифты DejaVu.
cd "$(dirname "$0")" || exit 1
xelatex -interaction=nonstopmode presentation.tex > /dev/null 2>&1
xelatex -interaction=nonstopmode presentation.tex > /dev/null 2>&1   # второй проход — оглавление
rm -f *.aux *.log *.out *.toc
[ -f presentation.pdf ] && echo "готово: presentation.pdf ($(stat -c%s presentation.pdf) байт)" || echo "сборка не удалась"
