"""Clustering of the LSH similarity graph with GraphFrames: connected components or label propagation.

Edges with Jaccard >= threshold are kept (the LSH edge list was computed once at the lowest threshold).
With a --dedup edge list the graph is over feature sets (representatives); every sample inherits the cluster
of its set. Samples without any edge, and samples left without features by the frequent-feature filter,
are singleton clusters, so every run is evaluated on the same samples (all with imports, sample_rank < n).
Only the graph algorithm (plus writing the set-level result) is timed.

Usage:
    docker compose exec spark-master spark-submit jobs/06_cluster.py \
        --edges lsh_maxdf0.1_n400000_k5_dedup --n 400000 --threshold 0.5 --algo cc

Output: data/clusters/<edges>_t<T>_<algo>.parquet (sha256, avclass, cluster), a row appended to <results>/runs.csv

Author: Jiří Kantor (xkanto16)
"""
import argparse
import os
import time

import pandas as pd
from graphframes import GraphFrame
from pyspark.sql import SparkSession, functions as F

p = argparse.ArgumentParser()
p.add_argument("--edges", required=True, help="edge list name in data/edges/ (without .parquet)")
p.add_argument("--n", type=int, required=True, help="evaluate samples with sample_rank < n")
p.add_argument("--threshold", type=float, required=True, help="keep edges with Jaccard >= threshold")
p.add_argument("--algo", choices=["cc", "lpa"], required=True)
p.add_argument("--max-iter", type=int, default=5, help="label propagation rounds")
p.add_argument("--rep", type=int, default=1, help="repetition number (only recorded)")
p.add_argument("--results", default="/app/results/e2")
args = p.parse_args()
name = f"{args.edges}_t{args.threshold:g}_{args.algo}" + (f"{args.max_iter}" if args.algo == "lpa" else "")

spark = SparkSession.builder.appName(f"06-cluster-{name}-r{args.rep}").getOrCreate()
spark.sparkContext.setCheckpointDir("/app/data/checkpoints")   # CC needs it; /app is shared by all workers


def quality(assign):
    """assign: DataFrame (cluster, avclass) per sample -> purity, completeness and cluster-size statistics."""
    cf = assign.groupBy("cluster", "avclass").count().cache()
    n = cf.agg(F.sum("count")).first()[0]
    purity = cf.groupBy("cluster").agg(F.max("count").alias("m")).agg(F.sum("m")).first()[0] / n
    completeness = cf.groupBy("avclass").agg(F.max("count").alias("m")).agg(F.sum("m")).first()[0] / n
    sizes = cf.groupBy("cluster").agg(F.sum("count").alias("size"))
    s = sizes.agg(F.count("*").alias("clusters"), F.max("size").alias("largest"),
                  F.sum(F.when(F.col("size") == 1, 1).otherwise(0)).alias("singletons")).first()
    return dict(samples=n, clusters=s.clusters, singletons=s.singletons, largest=s.largest,
                in_nontrivial=(n - s.singletons) / n, purity=purity, completeness=completeness)


# self-check on a hand-computed example: clusters {8 zbot + 2 xtrat}, {3 xtrat}, {2 zbot}
toy = quality(spark.createDataFrame([(1, "zbot")] * 8 + [(1, "xtrat")] * 2 + [(2, "xtrat")] * 3 + [(3, "zbot")] * 2,
                                    ["cluster", "avclass"]))
assert abs(toy["purity"] - 13 / 15) < 1e-12 and abs(toy["completeness"] - 11 / 15) < 1e-12, toy

# load the edge list and the samples to evaluate on
samples = (spark.read.parquet("/app/data/vectors_maxdf1.parquet")   # all samples with imports, unfiltered
           .where(F.col("sample_rank") < args.n).select("sha256", "avclass"))
members_path = f"/app/data/edges/{args.edges}_members.parquet"
members = (spark.read.parquet(members_path) if os.path.exists(members_path)
           else samples.select("sha256", F.col("sha256").alias("rep")))
vertices = members.select(F.col("rep").alias("id")).distinct().cache()
edges = (spark.read.parquet(f"/app/data/edges/{args.edges}.parquet").where(F.col("jaccard") >= args.threshold)
         .select(F.col("a").alias("src"), F.col("b").alias("dst")).cache())
n_vertices, n_edges = vertices.count(), edges.count()

# build the graph and run the clustering algorithm
g = GraphFrame(vertices, edges)
out_sets = f"/app/data/clusters/_sets_{name}.parquet"
t0 = time.perf_counter()
if args.algo == "cc":
    # -1: no manual broadcast, AQE handles skewed joins (recommended by GraphFrames; same result, 91 s -> 75 s here)
    res = g.connectedComponents(broadcastThreshold=-1).select("id", F.col("component").alias("cluster"))
else:
    res = g.labelPropagation(maxIter=args.max_iter).select("id", F.col("label").alias("cluster"))
res.write.mode("overwrite").parquet(out_sets)
seconds = time.perf_counter() - t0

# expand to samples; no set (all features filtered out) -> own singleton cluster
sets = spark.read.parquet(out_sets)
assign = (samples.join(members, "sha256", "left").join(sets, F.col("rep") == F.col("id"), "left")
          .select("sha256", "avclass", F.coalesce(F.col("cluster").cast("string"), F.col("sha256")).alias("cluster")))

# write the sample-level assignment to a Parquet file
out = f"/app/data/clusters/{name}.parquet"
assign.write.mode("overwrite").parquet(out)

# compute quality metrics
q = quality(spark.read.parquet(out))
assert q["samples"] == samples.count()

# record the run in a CSV file
run = dict(edges_list=args.edges, n=args.n, threshold=args.threshold, algo=args.algo,
           max_iter=args.max_iter if args.algo == "lpa" else None, rep=args.rep, vertices=n_vertices,
           edges=n_edges, seconds=round(seconds, 2), **q)
os.makedirs(args.results, exist_ok=True)
path = f"{args.results}/runs.csv"
pd.DataFrame([run]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
print("CLUSTER " + "  ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in run.items()))
spark.stop()
