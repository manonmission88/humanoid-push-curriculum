#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
case "${1:-help}" in
  test) "$PYTHON" -m unittest discover -s learning/tests -v ;;
  smoke) "$PYTHON" -m unittest discover -s learning/tests -v; "$PYTHON" -m learning.experiment --smoke ;;
  train) "$PYTHON" -m learning.pilot && "$PYTHON" -m learning.experiment ;;
  evaluate) "$PYTHON" -m learning.experiment --evaluate-only ;;
  plot) "$PYTHON" -m learning.plot_results ;;
  demo) "$PYTHON" -m learning.demo ;;
  all) "$PYTHON" -m unittest discover -s learning/tests -v; "$PYTHON" -m learning.pilot && "$PYTHON" -m learning.experiment && "$PYTHON" -m learning.plot_results && "$PYTHON" -m learning.demo ;;
  *) echo 'Usage: bash learning/run.sh {test|smoke|train|evaluate|plot|demo|all}' >&2; exit 2 ;;
esac
