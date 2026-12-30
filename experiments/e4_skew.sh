#!/usr/bin/env bash
# E4: data skew in the LSH join. 4 variants (none / frequent-feature filter / merged identical sets / both),
# k = 5, n = 15000, 3 repetitions with different MinHash seeds. The untreated join is also run with AQE off:
# AQE coalesces its shuffle into ~5 partitions (small input, huge join output), which hides the straggler task.
# n = 15000: the untreated join writes ~10 GB of shuffle at 20k (n^2 growth) to the Docker disk, 15k keeps a margin.
# Starts from empty result files; keep the machine awake and otherwise idle while it runs.
#
# Usage: bash experiments/e4_skew.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f results/e4/runs.csv results/e4/stages.csv results/e4/tasks.csv
for seed in 1 2 3; do              # repetitions outermost, so slow drifts spread over all variants
  for variant in "--max-df 1" "--max-df 0.1" "--max-df 1 --dedup" "--max-df 0.1 --dedup"; do
    # shellcheck disable=SC2086  # $variant holds several arguments
    docker compose exec -T spark-master spark-submit jobs/05_lsh_join.py --n 15000 --tables 5 --seed "$seed" \
      $variant --results /app/results/e4 2>&1 | grep -E "^LSH|Error|Traceback"
  done
done
for seed in 1 2 3; do
  docker compose exec -T spark-master spark-submit --conf spark.sql.adaptive.enabled=false jobs/05_lsh_join.py \
    --n 15000 --tables 5 --seed "$seed" --max-df 1 --results /app/results/e4 2>&1 | grep -E "^LSH|Error|Traceback"
done
