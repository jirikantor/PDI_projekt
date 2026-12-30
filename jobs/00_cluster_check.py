"""Cluster check: tasks run on both workers and the shared /app works for writing and reading.

Usage:
    docker compose exec spark-master spark-submit --master spark://spark-master:7077 jobs/00_cluster_check.py

Author: Jiří Kantor (xkanto16)
"""
import shutil
import socket

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("cluster-check").getOrCreate()
sc = spark.sparkContext

# which hosts run the tasks (executor container hostnames)
hosts = sc.parallelize(range(400), 8).map(lambda _: socket.gethostname()).distinct().collect()
print("EXECUTOR_HOSTS", sorted(hosts))
assert len(hosts) >= 2, f"tasks ran only on {hosts}, expected at least 2 workers"

# executors write Parquet to /app, the driver reads it back -> everyone sees the same directory
path = "/app/data/_cluster_check"
spark.range(1_000_000).repartition(8).write.mode("overwrite").parquet(path)
n = spark.read.parquet(path).count()
print("PARQUET_ROWS", n)
assert n == 1_000_000
shutil.rmtree(path)

print("CLUSTER_OK")
spark.stop()
