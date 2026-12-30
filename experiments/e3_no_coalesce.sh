#!/usr/bin/env bash
# E3b repeated with AQE partition coalescing off: the join then keeps spark.sql.shuffle.partitions (200) tasks
# instead of the 2-5 that AQE picks from its small input. Same setup as experiments/e3_scaling.sh part b).
#
# Usage: bash experiments/e3_no_coalesce.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f results/e3/executors_no_coalesce/*.csv
for seed in 2 3 1; do
  for e in 1 2 3 4; do
    docker compose exec -T spark-master spark-submit \
      --conf spark.executor.cores=1 --conf spark.cores.max="$e" --conf spark.executor.memory=1400m \
      --conf spark.sql.adaptive.coalescePartitions.enabled=false \
      jobs/05_lsh_join.py --n 100000 --tables 5 --seed "$seed" --max-df 0.1 --dedup \
      --results /app/results/e3/executors_no_coalesce 2>&1 | grep -E "^LSH|Error|Traceback"
  done
done
