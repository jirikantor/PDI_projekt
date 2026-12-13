"""Cluster check: tasks run on both workers and the shared /app works for writing and reading.

docker compose exec spark-master spark-submit --master spark://spark-master:7077 jobs/00_cluster_check.py
"""
import shutil
import socket

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("cluster-check").getOrCreate()
sc = spark.sparkContext

# Which hosts run the tasks (executor container hostnames)
hosts = sc.parallelize(range(400), 8).map(lambda _: socket.gethostname()).distinct().collect()
print("EXECUTOR_HOSTS", sorted(hosts))
assert len(hosts) >= 2, f"tasks ran only on {hosts}, expected at least 2 workers"

# Executors write Parquet to /app, the driver reads it back -> everyone sees the same directory
path = "/app/data/_cluster_check"
spark.range(1_000_000).repartition(8).write.mode("overwrite").parquet(path)
n = spark.read.parquet(path).count()
print("PARQUET_ROWS", n)
assert n == 1_000_000
shutil.rmtree(path)

print("CLUSTER_OK")
spark.stop()
