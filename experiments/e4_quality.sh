#!/usr/bin/env bash
# E4, effect on cluster quality: clustering with vs without the >10% frequent-feature filter.
# Both variants merge identical sets (lossless: same recall, same connected components), so only the filter
# can change the result. n = 15000 as in e4_skew.sh: unfiltered LSH on all samples does not fit on the disk.
# The LSH seed is the repetition (CC and GraphX LPA are deterministic for given edges); the edge file name has
# no seed, so each seed's edges are clustered right after they are computed. All 15000 samples are evaluated.
# Starts from empty result files; keep the machine awake and otherwise idle while it runs.
#
# Usage: bash experiments/e4_quality.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."
R=results/e4_quality
rm -f $R/runs.csv $R/lsh/runs.csv $R/lsh/stages.csv $R/lsh/tasks.csv
for seed in 1 2 3; do
  for max_df in 1 0.1; do
    docker compose exec -T spark-master spark-submit jobs/05_lsh_join.py --n 15000 --tables 5 --seed "$seed" \
      --max-df "$max_df" --dedup --results /app/$R/lsh 2>&1 | grep -E "^LSH|Error|Traceback"
    for t in 0.3 0.5 0.7 0.9; do
      for algo in cc lpa; do
        docker compose exec -T spark-master spark-submit jobs/06_cluster.py --edges "lsh_maxdf${max_df}_n15000_k5_dedup" \
          --n 15000 --threshold "$t" --algo "$algo" --rep "$seed" --results /app/$R 2>&1 | grep -E "^CLUSTER|Error|Traceback"
      done
    done
  done
done
