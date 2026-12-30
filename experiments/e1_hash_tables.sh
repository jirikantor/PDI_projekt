#!/usr/bin/env bash
# E1: LSH recall, runtime and shuffle vs. number of hash tables on the 5k sample (exact reference
# must exist: jobs/04_exact_reference.py). 3 repetitions with different MinHash seeds.
# Starts from empty result files; keep the machine awake and otherwise idle while it runs.
#
# Usage: bash experiments/e1_hash_tables.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f results/e1/runs.csv results/e1/stages.csv results/e1/recall.csv
for seed in 1 2 3; do              # repetitions outermost, so slow drifts spread over all k
  for k in 1 2 3 5 10 20; do
    docker compose exec -T spark-master spark-submit jobs/05_lsh_join.py --n 5000 --tables "$k" --seed "$seed" \
      2>&1 | grep -E "^LSH|Error|Traceback"
  done
done
