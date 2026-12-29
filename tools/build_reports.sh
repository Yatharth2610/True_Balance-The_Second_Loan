#!/usr/bin/env bash
# Rebuild report/memo.pdf and report/read_aloud_sheet.pdf from report/src/*.html (deck.pdf is exported from the Claude Slides deck) (needs Google Chrome or Chromium).
# Charts come from tools/plot_reliability.py, benchmark.py, fairness_audit.py and selection_bias.py.
set -euo pipefail
cd "$(dirname "$0")/../report/src"
CHROME=$(command -v google-chrome || command -v chromium || command -v chromium-browser)
for f in memo read_aloud_sheet; do
  "$CHROME" --headless=new --no-sandbox --disable-gpu --no-pdf-header-footer --print-to-pdf="../$f.pdf" "$f.html" 2>/dev/null
  echo "wrote report/$f.pdf"
done
