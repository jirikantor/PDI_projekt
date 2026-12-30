"""EMBER 2018 JSONL -> Parquet with malicious samples that have an AVClass family.

Output columns: sha256, appeared, avclass, imports (map dll -> [functions], raw), histogram,
features (sorted distinct "dll!function", dll lowercased), n_imports (= size of features), sample_rank. Subsets for experiments are `sample_rank < N` (nested: 10k in 50k in 100k);
samples without imports get sample_rank = null because MinHashLSH cannot handle empty vectors.

Usage:
    docker compose exec spark-master spark-submit jobs/01_prepare_ember.py

Author: Jiří Kantor (xkanto16)
"""
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, LongType, MapType, StringType, StructField, StructType

SRC = "/app/data/raw/ember2018/*.jsonl"
DST = "/app/data/ember_malware.parquet"

# explicit schema, Spark parses only these fields
SCHEMA = StructType([
    StructField("sha256", StringType()),
    StructField("appeared", StringType()),
    StructField("label", LongType()),
    StructField("avclass", StringType()),
    StructField("imports", MapType(StringType(), ArrayType(StringType()))),
    StructField("histogram", ArrayType(LongType())),
])

spark = SparkSession.builder.appName("01-prepare-ember").getOrCreate()
# read the raw JSON lines with the schema above
raw = spark.read.schema(SCHEMA).json(SRC)

# avclass can be missing or empty -> such samples have no family label to evaluate against
has_family = F.col("avclass").isNotNull() & (F.trim("avclass") != "")
# row counts of the raw data, compared with the output at the end
stats = raw.agg(
    F.count("*").alias("rows"),
    F.sum((F.col("label") == 1).cast("int")).alias("malicious"),
    F.sum(((F.col("label") == 1) & has_family).cast("int")).alias("malicious_with_family"),
).first()

# keep malicious samples with a family and turn the imports map into a flat sorted set of "dll!function"
df = (raw.where((F.col("label") == 1) & has_family)
      .drop("label")
      # DLL names are case-insensitive on Windows, function names are not -> lowercase only the DLL
      # ordinal imports ("ordinal161") are kept, empty function names dropped
      .withColumn("features", F.coalesce(F.array_sort(F.array_distinct(F.flatten(F.transform(
          F.map_entries("imports"),
          lambda e: F.transform(F.filter(e["value"], lambda f: f != ""),
                                lambda f: F.concat(F.lower(e["key"]), F.lit("!"), f)))))),
          F.array().cast("array<string>")))
      .withColumn("n_imports", F.size("features")))

# deterministic, nested subsets: rank by a hash of sha256
ranks = (df.where("n_imports > 0").select("sha256")
         .withColumn("sample_rank", F.row_number().over(
             Window.orderBy(F.xxhash64("sha256"), "sha256")) - 1))
# attach the ranks and write; the left join keeps samples without imports (sample_rank = null)
df.join(ranks, "sha256", "left").repartition(16).write.mode("overwrite").parquet(DST)

# read the result back and collect numbers for the checks below
out = spark.read.parquet(DST)
o = out.agg(
    F.count("*").alias("rows"),
    F.countDistinct("sha256").alias("distinct_sha256"),
    F.sum((F.col("n_imports") == 0).cast("int")).alias("no_imports"),
    F.max("sample_rank").alias("max_rank"),
    F.countDistinct("avclass").alias("families"),
    F.sum(F.exists("features", lambda x: F.substring_index(x, "!", 1)
                   != F.lower(F.substring_index(x, "!", 1))).cast("int")).alias("not_lowercased"),
).first()

print(f"JSONL rows={stats.rows} malicious={stats.malicious} "
      f"malicious_with_family={stats.malicious_with_family}")
print(f"PARQUET rows={o.rows} distinct_sha256={o.distinct_sha256} no_imports={o.no_imports} "
      f"usable={o.max_rank + 1} families={o.families}")
# checks: no sample lost or duplicated, ranks are 0..N-1 without gaps, all DLL names lowercased
assert o.rows == stats.malicious_with_family == o.distinct_sha256
assert o.max_rank + 1 == o.rows - o.no_imports
assert o.not_lowercased == 0
spark.stop()
