"""Feature preparation: import sets -> sparse binary vectors for MinHashLSH.

CountVectorizer gives every distinct "dll!function" its own index (exact, no hash collisions);
the fitted vocabulary maps indices back to import names.
--max-df < 1 drops features present in more than that share of samples (frequent-feature
filter for the data-skew experiment); samples left with no feature are dropped and counted.

Usage:
    docker compose exec spark-master spark-submit jobs/03_vectorize.py [--max-df 0.1]

Output: data/vectors_maxdf<X>.parquet (sha256, avclass, sample_rank, n_imports, vec), data/models/cv_maxdf<X>

Author: Jiří Kantor (xkanto16)
"""
import argparse
import itertools
import time

from pyspark.ml.feature import CountVectorizer
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import IntegerType

p = argparse.ArgumentParser()
p.add_argument("--max-df", type=float, default=1.0, help="max share of samples a feature may occur in (1.0 = no filter)")
args = p.parse_args()
assert 0 < args.max_df <= 1
tag = f"maxdf{args.max_df:g}"
VOCAB_SIZE = 1 << 20   # default is 2^18 = 262,144 < 542,184 distinct imports -> would silently drop rare ones

spark = SparkSession.builder.appName(f"03-vectorize-{tag}").getOrCreate()
t0 = time.time()
# load samples with at least one import
base = (spark.read.parquet("/app/data/ember_malware.parquet").where("n_imports > 0")
        .select("sha256", "avclass", "sample_rank", "n_imports", "features"))

# binary vectors: a sample either has the import (1) or not (0)
cv = CountVectorizer(inputCol="features", outputCol="vec", binary=True, minDF=1.0, vocabSize=VOCAB_SIZE)
if args.max_df < 1:
    # set the maxDF parameter to drop features present in more than that share of samples
    # (only when filtering: Spark reads maxDF = 1.0 as "at most 1 sample", not as 100 %)
    cv.setMaxDF(args.max_df)
# learn the vocabulary (import name -> index)
model = cv.fit(base)
vocab = len(model.vocabulary)
assert vocab < VOCAB_SIZE, "vocabulary truncated, raise VOCAB_SIZE"

# turn the import sets into vectors and count their non-zeros (0 = all features filtered out)
nnz = F.udf(lambda v: v.numNonzeros(), IntegerType())
vec = model.transform(base).withColumn("nnz", nnz("vec"))
# write the non-empty vectors and the fitted model (its vocabulary is needed to decode the indices)
out_path = f"/app/data/vectors_{tag}.parquet"
(vec.where("nnz > 0").select("sha256", "avclass", "sample_rank", "n_imports", "vec")
 .write.mode("overwrite").parquet(out_path))
model.write().overwrite().save(f"/app/data/models/cv_{tag}")

# summary: samples left empty and samples whose vector lost some features
s = vec.agg(F.count("*").alias("rows"), F.sum((F.col("nnz") == 0).cast("int")).alias("empty"),
            F.sum("nnz").alias("nnz"), F.sum((F.col("nnz") != F.col("n_imports")).cast("int")).alias("changed")).first()
print(f"VECTORIZE {tag}: vocabulary {vocab}  samples {s.rows}  empty (dropped) {s.empty}  "
      f"kept {s.rows - s.empty}  non-zeros {s.nnz}  {time.time() - t0:.1f}s")

# check that the Jaccard similarity of the original sets is preserved in the sparse vectors (only for max_df=1, otherwise some features are dropped)
if args.max_df == 1:
    # without a filter every feature is in the vocabulary: vectors must encode the sets exactly
    assert s.empty == 0 and s.changed == 0
    rows = spark.read.parquet(out_path).join(base.select("sha256", "features"), "sha256") \
        .where("sample_rank < 300").collect()
    # Jaccard of the original sets vs. Jaccard of the vector indices, all pairs of 300 samples
    for a, b in itertools.combinations(rows, 2):
        ja = len(set(a.features) & set(b.features)) / len(set(a.features) | set(b.features))
        ia, ib = set(a.vec.indices), set(b.vec.indices)
        assert abs(ja - len(ia & ib) / len(ia | ib)) < 1e-12
    print(f"JACCARD_CHECK OK on {len(rows) * (len(rows) - 1) // 2} pairs")
spark.stop()
