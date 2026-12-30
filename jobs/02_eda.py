"""Exploratory analysis of the prepared dataset: feature (import) frequencies, set sizes, families.

Writes small CSV tables to results/eda/ (plotted by plots/eda.py) and prints a summary.

Usage:
    docker compose exec spark-master spark-submit jobs/02_eda.py

Author: Jiří Kantor (xkanto16)
"""
import os

from pyspark.sql import SparkSession, functions as F

SRC = "/app/data/ember_malware.parquet"
OUT = "/app/results/eda"
THRESHOLDS = [0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50]   # document-frequency cut-offs (share of samples)

spark = SparkSession.builder.appName("02-eda").getOrCreate()
os.makedirs(OUT, exist_ok=True)


# helper to save a small table as CSV and return it as a pandas DataFrame
def save(df, name):
    pdf = df.toPandas()
    pdf.to_csv(f"{OUT}/{name}.csv", index=False)
    return pdf


# samples with at least one import; cached because most tables below start from it
base = spark.read.parquet(SRC).where("n_imports > 0").select("sha256", "avclass", "features", "n_imports").cache()
n = base.count()

# document frequency = in how many samples a feature occurs (features are distinct per sample)
exploded = base.select("sha256", F.explode("features").alias("feature"))
dfreq = exploded.groupBy("feature").agg(F.count("*").alias("df")).cache()
# number of distinct features and of non-zeros (sample-feature pairs)
vocab = dfreq.count()
nnz = exploded.count()

# the 50 most frequent features and the histogram of document frequencies
save(dfreq.orderBy(F.desc("df"), "feature").limit(50).withColumn("share", F.col("df") / n), "top_features")
save(dfreq.groupBy("df").agg(F.count("*").alias("n_features")).orderBy("df"), "df_histogram")

# what a frequent-feature filter would remove: features above the cut-off, their share of all
# non-zeros and samples left with no feature at all
min_df = exploded.join(dfreq, "feature").groupBy("sha256").agg(F.min("df").alias("min_df")).cache()
rows = []
for t in THRESHOLDS:
    lim = t * n
    above = dfreq.where(F.col("df") > lim).agg(F.count("*").alias("k"), F.sum("df").alias("occ")).first()
    # a sample whose rarest feature is above the cut-off would lose all its features
    rows.append((t, above.k, (above.occ or 0) / nnz, min_df.where(F.col("min_df") > lim).count()))
thr = spark.createDataFrame(rows, "threshold double, removed_features long, removed_nnz_share double, "
                                  "emptied_samples long")
thr_pdf = save(thr, "filter_thresholds")

# set sizes per sample
save(base.groupBy("n_imports").agg(F.count("*").alias("samples")).orderBy("n_imports"), "imports_per_sample")
q = base.select(F.percentile_approx("n_imports", [0.1, 0.5, 0.9, 0.99]).alias("q")).first().q

# tiny sets: identical small sets give Jaccard = 1 regardless of family -> may merge families
small = base.where("n_imports <= 3")
save(small.groupBy(F.concat_ws(" ", "features").alias("feature_set"))
     .agg(F.count("*").alias("samples"), F.countDistinct("avclass").alias("families"),
          F.slice(F.array_sort(F.collect_set("avclass")), 1, 5).alias("some_families"))
     .orderBy(F.desc("samples")).limit(30), "small_sets")

# DLL names without an extension (would need an extra normalization rule if frequent)
no_ext = dfreq.where(~F.substring_index("feature", "!", 1).contains("."))
no_ext_occ = no_ext.agg(F.sum("df")).first()[0] or 0

# family sizes, and how many families the nested subsets contain
fam = save(base.groupBy("avclass").agg(F.count("*").alias("samples")).orderBy(F.desc("samples")), "family_sizes")
sub = save(spark.read.parquet(SRC).where("sample_rank IS NOT NULL")
           .select(*[F.countDistinct(F.when(F.col("sample_rank") < k, F.col("avclass"))).alias(f"families_{k}")
                     for k in (10_000, 50_000, 100_000)]), "families_in_subsets")

# print the summary
print(f"SAMPLES {n}  features(nnz) {nnz}  mean set size {nnz / n:.1f}  n_imports p10/p50/p90/p99 {q}")
print(f"VOCAB {vocab}  df=1 {dfreq.where('df = 1').count()}  df>=2 {dfreq.where('df >= 2').count()}")
print(f"NO_EXTENSION_DLL features {no_ext.count()} occurrences {no_ext_occ} ({no_ext_occ / nnz:.2%} of nnz)")
print(f"TINY_SETS n_imports<=3: {small.count()}  n_imports==1: {base.where('n_imports = 1').count()}")
print("FILTER\n" + thr_pdf.to_string(index=False))
print(f"FAMILIES {len(fam)}  >=10: {(fam.samples >= 10).sum()}  >=100: {(fam.samples >= 100).sum()}  "
      f">=1000: {(fam.samples >= 1000).sum()}  top5 share {fam.samples[:5].sum() / n:.1%}")
print("FAMILIES_IN_SUBSETS", sub.iloc[0].to_dict())
assert fam.samples.sum() == n
spark.stop()
