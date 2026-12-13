"""EMBER 2018 JSONL -> Parquet with malicious samples that have an AVClass family.

Output columns: sha256, appeared, avclass, imports (map dll -> [functions], raw), histogram,
n_imports, sample_rank. Subsets for experiments are `sample_rank < N` (nested: 10k in 50k in 100k);
samples without imports get sample_rank = null because MinHashLSH cannot handle empty vectors.

docker compose exec spark-master spark-submit jobs/01_prepare_ember.py
"""
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, LongType, MapType, StringType, StructField, StructType

SRC = "/app/data/raw/ember2018/*.jsonl"
DST = "/app/data/ember_malware.parquet"

# Explicit schema: Spark parses only these fields and skips the 9.4 GB schema-inference pass
SCHEMA = StructType([
    StructField("sha256", StringType()),
    StructField("appeared", StringType()),
    StructField("label", LongType()),
    StructField("avclass", StringType()),
    StructField("imports", MapType(StringType(), ArrayType(StringType()))),
    StructField("histogram", ArrayType(LongType())),
])

spark = SparkSession.builder.appName("01-prepare-ember").getOrCreate()
raw = spark.read.schema(SCHEMA).json(SRC)

has_family = F.col("avclass").isNotNull() & (F.trim("avclass") != "")
stats = raw.agg(
    F.count("*").alias("rows"),
    F.sum((F.col("label") == 1).cast("int")).alias("malicious"),
    F.sum(((F.col("label") == 1) & has_family).cast("int")).alias("malicious_with_family"),
).first()

df = (raw.where((F.col("label") == 1) & has_family)
      .drop("label")
      .withColumn("n_imports", F.coalesce(
          F.aggregate(F.map_values("imports"), F.lit(0), lambda acc, fs: acc + F.size(fs)), F.lit(0))))

# Deterministic, nested subsets: rank by a hash of sha256 (computed on the small id column only)
ranks = (df.where("n_imports > 0").select("sha256")
         .withColumn("sample_rank", F.row_number().over(
             Window.orderBy(F.xxhash64("sha256"), "sha256")) - 1))
df.join(ranks, "sha256", "left").repartition(16).write.mode("overwrite").parquet(DST)

out = spark.read.parquet(DST)
o = out.agg(
    F.count("*").alias("rows"),
    F.countDistinct("sha256").alias("distinct_sha256"),
    F.sum((F.col("n_imports") == 0).cast("int")).alias("no_imports"),
    F.max("sample_rank").alias("max_rank"),
    F.countDistinct("avclass").alias("families"),
).first()

print(f"JSONL rows={stats.rows} malicious={stats.malicious} "
      f"malicious_with_family={stats.malicious_with_family}")
print(f"PARQUET rows={o.rows} distinct_sha256={o.distinct_sha256} no_imports={o.no_imports} "
      f"usable={o.max_rank + 1} families={o.families}")
assert o.rows == stats.malicious_with_family == o.distinct_sha256
assert o.max_rank + 1 == o.rows - o.no_imports
spark.stop()
