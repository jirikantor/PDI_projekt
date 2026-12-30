#!/usr/bin/env bash
# E3: scaling of the LSH join (merged identical sets + >10% feature filter, k = 5, 3 MinHash seeds).
#  a) runtime vs number of samples on the standard cluster (2 executors x 2 cores), n = 10k ... all
#  b) speed-up vs number of executors (1-core executors, 1..4) on n = 100k; 1.4 GB each so two fit in a 3 GB worker
# Seed 1 runs last, so the full-data edge list left in data/edges/ is the seed-1 one that E2 clustered.
# Starts from empty result files; keep the machine awake and otherwise idle while it runs.
#
# Usage: bash experiments/e3_scaling.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f results/e3/size/*.csv results/e3/executors/*.csv
lsh() {
  docker compose exec -T spark-master spark-submit "$@" 2>&1 | grep -E "^LSH|Error|Traceback"
}
for seed in 2 3 1; do
  for n in 10000 50000 100000 200000 400000; do
    lsh jobs/05_lsh_join.py --n "$n" --tables 5 --seed "$seed" --max-df 0.1 --dedup --results /app/results/e3/size
  done
done
for seed in 2 3 1; do
  for e in 1 2 3 4; do
    lsh --conf spark.executor.cores=1 --conf spark.cores.max="$e" --conf spark.executor.memory=1400m \
      jobs/05_lsh_join.py --n 100000 --tables 5 --seed "$seed" --max-df 0.1 --dedup --results /app/results/e3/executors
  done
done
