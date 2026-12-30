"""Similar samples inside the cluster of one malware family (live demo).

Takes the family's largest cluster in an assignment from 06_cluster.py, lists its biggest sets of identical
samples and the most similar pairs of distinct sets (the graph edges inside the cluster) with the Jaccard
similarity and the imports they share or not. Imports are the ones LSH compared (after the --max-df filter).

Usage:
    docker compose exec spark-master spark-submit jobs/08_neighbours.py \
        --clusters lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc --family zusy

Output: results/neighbours/<clusters>_<family>.csv (one row per pair)

Author: Jiří Kantor (xkanto16)
"""
import argparse
import os
import re

import pandas as pd
from pyspark.ml.feature import CountVectorizerModel
from pyspark.sql import SparkSession, functions as F

p = argparse.ArgumentParser()
p.add_argument("--clusters", required=True, help="assignment name in data/clusters/ (without .parquet)")
p.add_argument("--family", required=True, help="avclass family; its largest cluster is shown")
p.add_argument("--top", type=int, default=8, help="number of pairs and sets to show")
p.add_argument("--results", default="/app/results")
args = p.parse_args()

# the assignment name encodes the edge list and threshold: <edges>_t<T>_<algo>
edges_name, t = re.fullmatch(r"(.+)_t([\d.]+)_(cc|lpa\d+)", args.clusters).groups()[:2]
t = float(t)
vtag = re.search(r"maxdf[\d.]+", edges_name).group()

spark = SparkSession.builder.appName("08-neighbours").getOrCreate()
# load the cluster assignment and the sets of identical samples
assign = spark.read.parquet(f"/app/data/clusters/{args.clusters}.parquet")
members = spark.read.parquet(f"/app/data/edges/{edges_name}_members.parquet")   # sha256 -> rep of its set

# find the cluster with most samples of the family (ties: smallest id) and take all its samples
fam = assign.where(F.col("avclass") == args.family)
fam_n = fam.count()
assert fam_n, f"family {args.family} not in {args.clusters}"
best = fam.groupBy("cluster").count().orderBy(F.desc("count"), "cluster").first()
cl = assign.where(F.col("cluster") == best.cluster).join(members, "sha256", "left").cache()
size = cl.count()
print(f"FAMILY {args.family}: {fam_n} samples, {best['count']} ({best['count'] / fam_n:.1%}) in one cluster "
      f"of {size} samples ({best['count'] / size:.1%} {args.family}), "
      f"{cl.select('avclass').distinct().count()} families in it")

# sets of identical samples in the cluster
sets = (cl.groupBy("rep").agg(F.count("*").alias("samples"),
                              F.countDistinct("avclass").alias("families"),
                              F.mode("avclass").alias("top_family")).cache())
print(f"{sets.count()} distinct import sets; largest:")
sets.orderBy(F.desc("samples"), "rep").show(args.top, truncate=False)

# graph edges between distinct sets of the cluster, most similar first (ties: bigger sets first)
s = sets.select("rep", "samples", "top_family")
pairs = (spark.read.parquet(f"/app/data/edges/{edges_name}.parquet").where(F.col("jaccard") >= t)
         .join(s.toDF("a", "samples_a", "family_a"), "a").join(s.toDF("b", "samples_b", "family_b"), "b")
         .orderBy(F.desc("jaccard"), F.desc(F.col("samples_a") + F.col("samples_b")), "a", "b")
         .limit(args.top).toPandas())

# decode the compared import sets: vector indices -> "dll!function"
vocab = CountVectorizerModel.load(f"/app/data/models/cv_{vtag}").vocabulary
reps = set(pairs.a) | set(pairs.b)
vec = {r.sha256: {vocab[i] for i in r.vec.indices}
       for r in spark.read.parquet(f"/app/data/vectors_{vtag}.parquet")
       .where(F.col("sha256").isin(list(reps))).select("sha256", "vec").collect()}

# for every pair, split the imports into shared ones and those only one side has
rows = []
for r in pairs.itertuples():
    A, B = vec[r.a], vec[r.b]
    # self-check: the edge's Jaccard equals the one of the decoded sets
    assert abs(len(A & B) / len(A | B) - r.jaccard) < 1e-9, (r.a, r.b)
    rows.append(dict(sha256_a=r.a, family_a=r.family_a, samples_a=r.samples_a,
                     sha256_b=r.b, family_b=r.family_b, samples_b=r.samples_b,
                     jaccard=round(r.jaccard, 4), shared=len(A & B),
                     only_a="; ".join(sorted(A - B)), only_b="; ".join(sorted(B - A)),
                     shared_imports="; ".join(sorted(A & B))))
    print(f"\nJ = {r.jaccard:.3f}  {r.a[:16]}… ({r.family_a}, set of {r.samples_a})  "
          f"{r.b[:16]}… ({r.family_b}, set of {r.samples_b})")
    print(f"  shared {len(A & B)}: {', '.join(sorted(A & B)[:6])}{' …' if len(A & B) > 6 else ''}")
    print(f"  only a: {', '.join(sorted(A - B)) or '-'}")
    print(f"  only b: {', '.join(sorted(B - A)) or '-'}")

# save the pairs to a CSV file
os.makedirs(f"{args.results}/neighbours", exist_ok=True)
pd.DataFrame(rows).to_csv(f"{args.results}/neighbours/{args.clusters}_{args.family}.csv", index=False)
spark.stop()
