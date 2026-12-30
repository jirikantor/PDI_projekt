"""Evaluation of cluster assignments against family labels: how large families are split or merged,
plus the export of the best assignment.

For each of the --top largest families and each assignment in --clusters: number of nontrivial clusters
(size >= 2) the family falls into, how many of its samples are singletons, the share of the family in its
largest cluster (per-family completeness), and who else is in that cluster (merging).

Usage:
    docker compose exec spark-master spark-submit jobs/07_evaluate.py \
        --clusters lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc lsh_maxdf0.1_n400000_k5_dedup_t0.3_cc \
        --export lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc

Output: results/families/families.csv, results/best/clusters_<export>.csv.gz (sha256, avclass, cluster
numbered by size, 0 = largest), results/best/cluster_sizes.csv

Author: Jiří Kantor (xkanto16)
"""
import argparse
import os

import pandas as pd
from pyspark.sql import SparkSession, Window, functions as F

p = argparse.ArgumentParser()
p.add_argument("--clusters", nargs="+", required=True, help="assignment names in data/clusters/ (without .parquet)")
p.add_argument("--export", help="assignment to export as the best configuration")
p.add_argument("--top", type=int, default=8, help="number of largest families in the table")
p.add_argument("--results", default="/app/results")
args = p.parse_args()

spark = SparkSession.builder.appName("07-evaluate").getOrCreate()
runs = pd.read_csv(f"{args.results}/e2/runs.csv")   # metrics computed by 06_cluster.py, used as a cross-check
# rebuild the assignment names used by 06_cluster.py (<edges>_t<T>_<algo>)
runs["name"] = (runs.edges_list + "_t" + runs.threshold.map("{:g}".format) + "_" + runs.algo
                + runs.max_iter.map(lambda m: "" if pd.isna(m) else str(int(m))))


# one table row per large family: how it is split into clusters and which families it is mixed with
def families(name):
    assign = spark.read.parquet(f"/app/data/clusters/{name}.parquet")
    # samples per (cluster, family), with the cluster size and the family size attached
    cf = assign.groupBy("cluster", "avclass").count()
    size = cf.groupBy("cluster").agg(F.sum("count").alias("size"))
    fam = cf.groupBy("avclass").agg(F.sum("count").alias("samples"))
    cf = cf.join(size, "cluster").join(fam, "avclass").cache()
    n = fam.agg(F.sum("samples")).first()[0]

    # cross-check: per-family maxima sum to the completeness 06_cluster.py reported
    completeness = cf.groupBy("avclass").agg(F.max("count").alias("m")).agg(F.sum("m")).first()[0] / n
    expected = runs.loc[runs.name == name, "completeness"]
    assert len(expected) and abs(expected.iloc[0] - completeness) < 1e-9, (name, completeness, expected.tolist())

    # the largest families
    top = [r.avclass for r in fam.orderBy(F.desc("samples"), "avclass").limit(args.top).collect()]
    rows = []
    for f in top:
        c = cf.where(F.col("avclass") == f)
        best = c.orderBy(F.desc("count"), "cluster").first()   # the family's largest cluster (ties: smallest id)
        # other families in the same cluster, biggest first
        other = (cf.where((F.col("cluster") == best.cluster) & (F.col("avclass") != f))
                 .orderBy(F.desc("count"), "avclass").collect())
        # clusters the family is split into, and its samples that stayed alone
        stats = c.agg(F.sum(F.when(F.col("size") > 1, 1).otherwise(0)).alias("clusters"),
                      F.sum(F.when(F.col("size") == 1, F.col("count")).otherwise(0)).alias("singletons")).first()
        rows.append(dict(
            assignment=name, family=f, samples=best.samples,
            clusters=stats.clusters,                                  # nontrivial clusters containing the family
            singletons=stats.singletons,                              # family samples alone in their cluster
            top_share=round(best["count"] / best.samples, 4),         # per-family completeness
            top_cluster_size=best["size"],
            top_cluster_family_share=round(best["count"] / best["size"], 4),
            top_cluster_families=len(other) + 1,
            top_other_family=other[0].avclass if other else "",
            top_other_share=round(other[0]["count"] / best["size"], 4) if other else 0.0))
    return n, rows


# evaluate all given assignments and save them as one table
table = []
for name in args.clusters:
    n, rows = families(name)
    table += rows
    print(f"FAMILIES {name}: {n} samples")
os.makedirs(f"{args.results}/families", exist_ok=True)
table = pd.DataFrame(table)
table.to_csv(f"{args.results}/families/families.csv", index=False)
print(table.to_string(index=False))

if args.export:
    # number clusters by size (0 = largest; ties by original id) so the file reads top-down
    assign = spark.read.parquet(f"/app/data/clusters/{args.export}.parquet")
    size = assign.groupBy("cluster").agg(F.count("*").alias("size"))
    rank = size.withColumn("id", F.row_number().over(Window.orderBy(F.desc("size"), "cluster")) - 1)
    out = (assign.join(rank, "cluster").select("sha256", "avclass", F.col("id").alias("cluster"), "size")
           .toPandas().sort_values(["cluster", "sha256"]))
    # every evaluated sample must be in the export exactly once
    assert len(out) == runs.loc[runs.name == args.export, "samples"].iloc[0] and out.sha256.is_unique
    os.makedirs(f"{args.results}/best", exist_ok=True)
    out.drop(columns="size").to_csv(f"{args.results}/best/clusters_{args.export}.csv.gz", index=False)

    # distribution of cluster sizes: number of clusters and samples per size range
    bins = [1, 2, 10, 100, 1000, 10000, float("inf")]
    labels = ["1", "2-9", "10-99", "100-999", "1000-9999", ">=10000"]
    sizes = out.drop_duplicates("cluster")[["size"]].assign(bin=lambda d: pd.cut(d["size"], bins, right=False,
                                                                                  labels=labels))
    hist = sizes.groupby("bin", observed=False)["size"].agg(clusters="count", samples="sum").reset_index()
    hist["sample_share"] = (hist.samples / len(out)).round(4)
    hist.to_csv(f"{args.results}/best/cluster_sizes.csv", index=False)
    print(f"EXPORT {args.export}: {len(out)} samples, {len(sizes)} clusters")
    print(hist.to_string(index=False))
spark.stop()
