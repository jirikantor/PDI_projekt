"""LSH similarity join: MinHashLSH.approxSimilarityJoin -> edge list in Parquet, with cost metrics and recall.

One run = one configuration. Only the join itself is timed (vectors are cached before the timer).
Metrics come from the driver's own REST API (shuffle bytes, task-time quantiles per stage of the timed job group).
If an exact reference exists for the same sample (jobs/04_exact_reference.py), recall is computed as well.

docker compose exec spark-master spark-submit jobs/05_lsh_join.py --n 5000 --tables 5 --seed 1
Output: data/edges/lsh_maxdf<X>_n<N>_k<K>.parquet (a, b, jaccard; a < b), rows appended to
        <results>/runs.csv, <results>/stages.csv and (with a reference) <results>/recall.csv
"""
import argparse
import json
import os
import time
import urllib.request

import pandas as pd
from pyspark.ml.feature import MinHashLSH
from pyspark.sql import SparkSession, functions as F

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, required=True, help="use samples with sample_rank < n")
p.add_argument("--tables", type=int, required=True, help="numHashTables")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--min-sim", type=float, default=0.3, help="keep pairs with Jaccard >= min-sim")
p.add_argument("--max-df", type=float, default=1.0, help="which vectors (frequent-feature filter) to use")
p.add_argument("--results", default="/app/results/e1")
args = p.parse_args()
vtag = f"maxdf{args.max_df:g}"
tag = f"{vtag}_n{args.n}_k{args.tables}"

spark = SparkSession.builder.appName(f"05-lsh-{tag}-s{args.seed}").getOrCreate()
sc = spark.sparkContext
vec = (spark.read.parquet(f"/app/data/vectors_{vtag}.parquet")
       .where(F.col("sample_rank") < args.n).select("sha256", "vec")
       # fixed task count: Parquet splitting gave ~5 partitions (idle cores); 24 divides evenly over 1-6 executors
       .repartition(24).cache())
samples = vec.count()

model = MinHashLSH(inputCol="vec", outputCol="hashes", numHashTables=args.tables, seed=args.seed).fit(vec)
# Spark keeps pairs with distance strictly < threshold; the epsilon keeps pairs with J == min-sim exactly
# (true Jaccard values are fractions with small denominators, far further apart than 1e-9)
threshold = 1 - args.min_sim + 1e-9
edges = (model.approxSimilarityJoin(vec, vec, threshold, distCol="dist")
         .select(F.col("datasetA.sha256").alias("a"), F.col("datasetB.sha256").alias("b"),
                 F.round(1 - F.col("dist"), 10).alias("jaccard"))
         .where("a < b"))   # self-join returns (x, x) and both orders of every pair

out = f"/app/data/edges/lsh_{tag}.parquet"
group = f"lsh-{tag}-s{args.seed}"
sc.setJobGroup(group, "timed LSH join")
t0 = time.perf_counter()   # monotonic: immune to wall-clock jumps (NTP, suspend)
edges.write.mode("overwrite").parquet(out)
seconds = time.perf_counter() - t0
sc.setJobGroup("other", "untimed")


# --- metrics of the timed job group from the driver's REST API ---
def api(path):
    with urllib.request.urlopen(f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}{path}") as r:
        return json.load(r)


for _ in range(30):   # the UI store is updated asynchronously by the listener bus
    jobs = [j for j in api("/jobs") if j.get("jobGroup") == group]
    if jobs and all(j["status"] != "RUNNING" for j in jobs):
        break
    time.sleep(1)
assert jobs and all(j["status"] == "SUCCEEDED" for j in jobs), jobs # jobs should be done by now

# for each stage of the timed job group, get the task summary (min/median/max duration) and shuffle bytes
stages = []
for sid in sorted({s for j in jobs for s in j["stageIds"]}):
    for st in api(f"/stages/{sid}"):
        if st["status"] != "COMPLETE":
            continue   # skipped stages (results reused) did no work
        # 0 is min, 0.5 is median, 1 is max
        q = api(f"/stages/{sid}/{st['attemptId']}/taskSummary?quantiles=0,0.5,1")["duration"]
        stages.append(dict(stage=sid, name=st["name"][:60], tasks=st["numTasks"],
                           shuffle_read=st["shuffleReadBytes"], shuffle_write=st["shuffleWriteBytes"],
                           task_min_ms=q[0], task_median_ms=q[1], task_max_ms=q[2]))
st = pd.DataFrame(stages)
# list of executors (driver excluded), with total cores
executors = [e for e in api("/executors") if e["id"] != "driver"]

# summary of the run
n_edges = spark.read.parquet(out).count()
run = dict(n=args.n, samples=samples, tables=args.tables, seed=args.seed, max_df=args.max_df,
           min_sim=args.min_sim, edges=n_edges, seconds=round(seconds, 2),
           shuffle_read=int(st.shuffle_read.sum()), shuffle_write=int(st.shuffle_write.sum()),
           executors=len(executors), cores=sum(e["totalCores"] for e in executors),
           slowest_stage_task_max_ms=int(st.task_max_ms.max()),
           slowest_stage_task_median_ms=int(st.loc[st.task_max_ms.idxmax(), "task_median_ms"]),
           aqe=spark.conf.get("spark.sql.adaptive.enabled"))
os.makedirs(args.results, exist_ok=True)

# helper to append a DataFrame to a CSV file, creating it if it doesn't exist
def append(df, name):
    path = f"{args.results}/{name}.csv"
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


append(pd.DataFrame([run]), "runs")
append(st.assign(n=args.n, tables=args.tables, seed=args.seed, max_df=args.max_df), "stages")
print(f"LSH {tag} seed {args.seed}: samples {samples}  edges {n_edges}  {seconds:.1f}s  "
      f"shuffle write {run['shuffle_write'] / 2**20:.1f} MiB  executors {run['executors']} ({run['cores']} cores)")
print(st.to_string(index=False))

# --- recall against the exact reference (same sample, same features) ---
ref = f"/app/data/exact/pairs_{vtag}_n{args.n}.parquet"
if os.path.exists(ref):
    # load the exact reference (j_exact) and the LSH result
    ex = spark.read.parquet(ref).withColumnRenamed("jaccard", "j_exact")
    lsh = spark.read.parquet(out)
    # LSH never invents edges: every LSH edge must be in the reference, with the same Jaccard
    assert lsh.join(ex, ["a", "b"], "left_anti").count() == 0, "LSH edge missing in the exact reference"
    assert lsh.join(ex, ["a", "b"]).where(F.abs(F.col("jaccard") - F.col("j_exact")) > 1e-9).count() == 0
    
    # recall
    # each similar pair from reference appends a "found" column: 1 if found by LSH, 0 if not; then compute recall per band and per min-sim threshold
    j = ex.join(lsh.select("a", "b", F.lit(1).alias("found")), ["a", "b"], "left").fillna(0, ["found"]).cache()
    band = F.when(F.col("j_exact") == 1, F.lit(1.0)).otherwise(F.floor(F.col("j_exact") * 10) / 10)
    rows = [dict(kind="band", x=r.band, pairs=r.pairs, found=r.found)
            for r in j.groupBy(band.alias("band")).agg(F.count("*").alias("pairs"), F.sum("found").alias("found")).collect()]
    
    # recall for thresholds 0.3, 0.4, ..., 0.9
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        for kind, cond in [("min_sim", F.col("j_exact") >= t),
                           ("min_sim_no_identical", (F.col("j_exact") >= t) & (F.col("j_exact") < 1))]:
            r = j.where(cond).agg(F.count("*").alias("pairs"), F.sum("found").alias("found")).first()
            rows.append(dict(kind=kind, x=t, pairs=r.pairs, found=r.found))
    # new table: recall = found / pairs, adds configuration columns n, tables, seed, max_df
    rec = pd.DataFrame(rows).assign(recall=lambda d: d.found / d.pairs, n=args.n, tables=args.tables,
                                    seed=args.seed, max_df=args.max_df)
    append(rec, "recall")
    print(rec[rec.kind != "band"].pivot(index="x", columns="kind", values="recall").round(4).to_string())
spark.stop()
