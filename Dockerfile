# Official Spark image + Python libraries needed by pyspark.ml (numpy) and by the plotting scripts.
FROM apache/spark:3.5.10-java17-python3
USER root
# numpy < 2: PySpark 3.5 is not fully compatible with numpy 2.x
RUN pip3 install --no-cache-dir numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.4
# HOME=/nonexistent in the base image -> give matplotlib a writable cache dir
ENV MPLCONFIGDIR=/tmp/matplotlib
# GraphFrames baked in (no download at run time, works offline): JVM jars on Spark's classpath + Python API.
# Its datasketches-java 6.2 dependency is left out: Spark ships 3.3, two versions on one classpath would clash
# (connected components and label propagation do not use it).
ARG GF=0.12.3
ARG MVN=https://repo1.maven.org/maven2/io/graphframes
RUN cd /opt/spark/jars \
 && curl -fsSLO $MVN/graphframes-spark3_2.12/$GF/graphframes-spark3_2.12-$GF.jar \
 && curl -fsSLO $MVN/graphframes-graphx-spark3_2.12/$GF/graphframes-graphx-spark3_2.12-$GF.jar \
 && echo "2930e6040cbad51076d0a1c258ad420d378882d3  graphframes-spark3_2.12-$GF.jar" | sha1sum -c - \
 && echo "befd8dd8711a8a84952228b5ef02dfd95516cb76  graphframes-graphx-spark3_2.12-$GF.jar" | sha1sum -c - \
 && pip3 install --no-cache-dir graphframes-py==$GF typing_extensions==4.12.2   # typing.override needs Python 3.12
USER spark
