#!/usr/bin/env bash
# E2: clustering quality vs similarity threshold, connected components vs label propagation (5 rounds),
# on the LSH graph of all samples (merged identical sets + >10% feature filter, k = 5, min similarity 0.3):
#   spark-submit jobs/05_lsh_join.py --n 400000 --tables 5 --seed 1 --max-df 0.1 --dedup --results /app/results/lsh_full
# 3 repetitions (runtime; LPA breaks ties randomly). One LPA run with 10 rounds per threshold checks convergence.
# Starts from an empty result file; keep the machine awake and otherwise idle while it runs.
#
# Usage: bash experiments/e2_threshold.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f results/e2/runs.csv
run() {
  docker compose exec -T spark-master spark-submit jobs/06_cluster.py --edges lsh_maxdf0.1_n400000_k5_dedup \
    --n 400000 --results /app/results/e2 "$@" 2>&1 | grep -E "^CLUSTER|Error|Traceback"
}
for rep in 1 2 3; do
  for t in 0.3 0.5 0.7 0.9; do
    run --threshold "$t" --algo cc --rep "$rep"
    run --threshold "$t" --algo lpa --max-iter 5 --rep "$rep"
  done
done
for t in 0.3 0.5 0.7 0.9; do
  run --threshold "$t" --algo lpa --max-iter 10 --rep 1
done
