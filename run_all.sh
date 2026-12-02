#!/usr/bin/env bash
# Reproduce every number and figure on the webpage (~30 min on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests
python scripts/01_check_data.py
python scripts/02_model_selection.py          # CV on training subjects only
python scripts/02b_confidence_thresholds.py   # 'uncertain' thresholds, training subjects only
python scripts/03_final_evaluation.py         # single evaluation on test subjects
python scripts/04_original_protocol_leakage.py
python scripts/05_robustness.py
python scripts/06_make_figures.py
python scripts/07_build_webpage.py
echo "Done. Open docs/index.html"
