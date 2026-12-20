#!/usr/bin/env bash
# Re-run the whole analysis: every notebook in order, each in a fresh kernel.
# Takes about four minutes. Run from the repository folder:  bash run_all.sh
#
# The raw data are already in data/raw. To download them again first (the providers
# may have revised them since 21 October 2026), run:  python code/01_get_data.py

set -euo pipefail
cd "$(dirname "$0")"

for notebook in 02_clean 03_explore 04_models 05_evaluate 06_robustness 07_gp; do
    echo "Running ${notebook}..."
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 "code/${notebook}.ipynb"
done

echo "Done. Figures are in figures/, tables and numbers in results/."
