#!/usr/bin/env bash
# Builds docs/images/workflow.svg and workflow_dark.svg from workflow.tex.
# Needs pdflatex (or set TEX=tectonic) and pdftocairo (poppler-utils).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TEX="${TEX:-pdflatex}"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
for variant in workflow workflow_dark; do
  if [ "$variant" = workflow_dark ]; then
    { echo '\def\darktheme{}'; cat "$HERE/workflow.tex"; } > "$WORK/$variant.tex"
  else
    cp "$HERE/workflow.tex" "$WORK/$variant.tex"
  fi
  (cd "$WORK" && "$TEX" "$variant.tex" > "$variant.out" 2>&1) || { tail -30 "$WORK/$variant.out"; exit 1; }
  pdftocairo -svg "$WORK/$variant.pdf" "$HERE/../images/$variant.svg"
done
echo "written: docs/images/workflow.svg, docs/images/workflow_dark.svg"
