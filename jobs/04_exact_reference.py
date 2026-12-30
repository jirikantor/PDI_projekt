"""Exact reference: brute-force Jaccard similarity of all pairs in a small sample (ground truth for LSH recall).

Every pair (a, b) of the first N samples (sample_rank < N) is compared; pairs with Jaccard >= --min-sim are
stored with their exact similarity, so recall can later be computed for any threshold >= min-sim.
Uses the same vectors as the LSH join (data/vectors_maxdf<X>.parquet), so both see identical features.

Usage:
    docker compose exec spark-master spark-submit jobs/04_exact_reference.py [--max-df 1] [--n 5000] [--min-sim 0.3]

Output: data/exact/pairs_maxdf<X>_n<N>.parquet (a, b, jaccard; a < b by sha256),
        results/exact/bands_maxdf<X>_n<N>.csv (pair counts per similarity band), results/exact/summary_...csv

Author: Jiří Kantor (xkanto16)
"""
import argparse
import os
import random
import time

import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import ArrayType, IntegerType

p = argparse.ArgumentParser()
p.add_argument("--max-df", type=float, default=1.0)
p.add_argument("--n", type=int, default=5000)
p.add_argument("--min-sim", type=float, default=0.3)
args = p.parse_args()
tag = f"maxdf{args.max_df:g}_n{args.n}"

spark = SparkSession.builder.appName(f"04-exact-{tag}").getOrCreate()
# load the first n samples, each as the list of its feature indices
indices = F.udf(lambda v: v.indices.tolist(), ArrayType(IntegerType()))
sample = (spark.read.parquet(f"/app/data/vectors_maxdf{args.max_df:g}.parquet")
          .where(F.col("sample_rank") < args.n)
          .select("sha256", indices("vec").alias("s"))
          .cache())
n = sample.count()

# all pairs, each once (a < b): Jaccard = intersection / union, where union = |A| + |B| - intersection
a = sample.select(F.col("sha256").alias("a"), F.col("s").alias("sa"))
b = sample.select(F.col("sha256").alias("b"), F.col("s").alias("sb"))
inter = F.size(F.array_intersect("sa", "sb"))
pairs = (a.crossJoin(F.broadcast(b)).where("a < b")   # the small side is copied to every executor, no shuffle
         .select("a", "b", (inter / (F.size("sa") + F.size("sb") - inter)).alias("jaccard")))

# compute the pairs and store the similar ones (timed)
t0 = time.time()
out = f"/app/data/exact/pairs_{tag}.parquet"
pairs.where(F.col("jaccard") >= args.min_sim).write.mode("overwrite").parquet(out)
seconds = time.time() - t0

# pair counts per band over ALL pairs: [0.0, 0.1), ..., [0.9, 1.0) and exactly 1.0 (identical sets)
band = F.when(F.col("jaccard") == 1, F.lit(1.0)).otherwise(F.floor(F.col("jaccard") * 10) / 10)
bands = pairs.groupBy(band.alias("band")).agg(F.count("*").alias("pairs")).orderBy("band").toPandas()
total, kept = int(bands.pairs.sum()), spark.read.parquet(out).count()

# save the band counts and a one-row summary
os.makedirs("/app/results/exact", exist_ok=True)
bands.to_csv(f"/app/results/exact/bands_{tag}.csv", index=False)
pd.DataFrame([dict(max_df=args.max_df, n=n, min_sim=args.min_sim, pairs_total=total,
                   pairs_kept=kept, seconds=round(seconds, 1))]).to_csv(f"/app/results/exact/summary_{tag}.csv", index=False)
print(f"EXACT {tag}: samples {n}  pairs {total}  pairs >= {args.min_sim}: {kept}  "
      f"identical (J=1): {int(bands.loc[bands.band == 1, 'pairs'].sum())}  {seconds:.1f}s")
print(bands.to_string(index=False))
# every pair of samples must have been compared exactly once
assert total == n * (n - 1) // 2

# independent check in plain Python on random pairs: present in the output iff J >= min-sim, with equal J
sets = {r.sha256: set(r.s) for r in sample.collect()}
ids = sorted(sets)
rnd = random.Random(42)
check = [tuple(sorted(rnd.sample(ids, 2))) for _ in range(3000)]
got = {(r.a, r.b): r.jaccard for r in spark.read.parquet(out)
       .join(spark.createDataFrame(check, "a string, b string"), ["a", "b"]).collect()}
for x, y in check:
    j = len(sets[x] & sets[y]) / len(sets[x] | sets[y])
    assert ((x, y) in got) == (j >= args.min_sim) and abs(got.get((x, y), j) - j) < 1e-12, (x, y, j)
print(f"PYTHON_CHECK OK on {len(check)} random pairs")
spark.stop()
