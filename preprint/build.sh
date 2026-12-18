#!/bin/sh
# Build the preprint. The source stays main.tex (spaces and parentheses break bibtex);
# the PDF is written as "Shakouri and Massoudieh 2026 (HERON).pdf".
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
mv main.pdf "Shakouri and Massoudieh 2026 (HERON).pdf"
echo "wrote Shakouri and Massoudieh 2026 (HERON).pdf"
