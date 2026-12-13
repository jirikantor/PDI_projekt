# Official Spark image + Python libraries needed by pyspark.ml (numpy) and by the plotting scripts.
FROM apache/spark:3.5.10-java17-python3
USER root
# numpy < 2: PySpark 3.5 is not fully compatible with numpy 2.x
RUN pip3 install --no-cache-dir numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.4
# HOME=/nonexistent in the base image -> give matplotlib a writable cache dir
ENV MPLCONFIGDIR=/tmp/matplotlib
USER spark
