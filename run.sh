#!/usr/bin/env bash
set -euo pipefail
case "${1:-help}" in
  test)
    python -m unittest discover -s tests -v
    ;;
  sample)
    python target_sampling_experiment.py
    python plot_target_sampling.py
    ;;
  check)
    python h1_push_simulation.py check --repo "${HUMANOIDBENCH_REPO:-../humanoid-bench}"
    ;;
  compare)
    python compare_controllers.py --repo "${HUMANOIDBENCH_REPO:-../humanoid-bench}" "${@:2}"
    ;;
  demo-fallback)
    python fallback_simulation.py --mode adaptive --episodes 2 --video
    ;;
  demo-hold)
    python h1_push_simulation.py demo --repo "${HUMANOIDBENCH_REPO:-../humanoid-bench}" \
      --controller hold --episodes 1 --steps 100 --mode original --video
    ;;
  demo-reach)
    python h1_push_simulation.py demo --repo "${HUMANOIDBENCH_REPO:-../humanoid-bench}" \
      --controller reach --episodes 1 --steps 170 --mode adaptive --video
    ;;
  *)
    echo 'Usage: bash run.sh {test|sample|check|compare|demo-hold|demo-reach|demo-fallback}'
    exit 2
    ;;
esac
