#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
case "${1:-check}" in
  check)
    sha256sum --quiet --check SHA256SUMS
    "$py" audit.py
    exit 0 ;;
  windows)
    mkdir -p heads trained results results2
    for script in verify_cache prompts intervention; do "$py" "$script.py"; done
    "$py" prefix.py vision
    "$py" prefix.py full
    for script in visual train_prefix run_probes extend_probes analyze_follow cross_check plot_follow; do
      "$py" "$script.py"
    done
    exit 0 ;;
  gpu)
    mkdir -p models outputs results2
    "$py" verify_cache.py
    "$py" prompts.py
    "$py" intervention.py
    "$py" bank.py
    "$py" distill.py
    "$py" evaluate.py
    "$py" controls.py gpu
    "$py" stability.py gpu ;;
  stats) "$py" controls.py
    "$py" stability.py ;;
  *) echo 'Use check, stats, windows, or gpu' >&2; exit 2 ;;
esac
"$py" metrics.py
"$py" sensitivity.py
"$py" report.py
"$py" seed_plot.py
"$py" build_pages.py
"$py" -m unittest -v test_mm
