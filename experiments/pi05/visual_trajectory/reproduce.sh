#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/.mpl"
export PYTHONPATH="$PWD/..:$PWD/../../openloop${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
case "${1:-audit}" in
  audit) "$PY" audit_results.py ;;
  trajectory)
    mkdir -p heads results
    "$PY" fetch_inputs.py trajectory
    "$PY" trajectory.py lift.hdf5 openloop.npz
    "$PY" stress.py
    "$PY" codec.py
    "$PY" -m unittest -v test_p0
    "$PY" plot.py trajectory
    ;;
  fetch)
    "$PY" fetch_inputs.py visual
    "$PY" ../fetch_expert.py
    "$PY" fetch_vlm.py
    "$PY" verify_cache.py
    ;;
  visual)
    mkdir -p heads results
    "$PY" verify_cache.py
    "$PY" prefix.py vision
    "$PY" prefix.py full
    "$PY" visual.py
    "$PY" replay.py
    "$PY" verify_final.py
    "$PY" summarize.py
    "$PY" plot.py visual
    "$PY" latency_chart.py
    "$PY" environment.py
    ;;
  *) echo "usage: bash reproduce.sh [audit|trajectory|fetch|visual]" >&2;exit 2;;
esac
