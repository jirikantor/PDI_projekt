# Distributed similarity graph and malware clustering

PDI project 7. Builds a similarity graph of malware samples from EMBER 2018 with Apache Spark
(MinHash LSH similarity join on sets of imported functions), clusters it with GraphFrames
(connected components, label propagation) and evaluates the clusters against AVClass family labels.

Report, slides and video (in Czech):

- technical report: [`docs/PDI_dokumentace.pdf`](docs/PDI_dokumentace.pdf)
- presentation slides: [`docs/prezentace.pdf`](docs/prezentace.pdf)
- video of the presentation and the live demo: <https://nextcloud.fit.vutbr.cz/s/FWy5Px6PzzZfGt3>

## System Overview
```text
EMBER 2018 JSONL ─► 01_prepare_ember: malicious samples with a family, import sets  ─► Parquet
                 ─► 03_vectorize: sparse binary vectors (optional >10 % frequent-feature filter)
                 ─► 05_lsh_join: MinHashLSH.approxSimilarityJoin (optional merge of identical sets) ─► edge list (Parquet)
                       │                                         │
   04_exact_reference (5k sample) ─► LSH recall      06_cluster: connected components / label propagation
                                                                 │
                                                     07_evaluate: purity, completeness, families, best export
                                                     08_neighbours: similar samples in a family's cluster
```

## Requirements

- Linux with Docker and Docker Compose v2 (tested on Ubuntu 24.04).
- About 16 GB RAM: the cluster containers take up to 3 + 4 + 4 GB.
- About 60 GB free disk on the Docker disk and in the repository folder: the data takes ~14 GB,
  the LSH join over all samples writes up to 23 GiB of shuffle into the containers' `/tmp`.
- Everything runs inside the containers (Spark 3.5.10, Java 17, Python 3.10, GraphFrames 0.12.3,
  numpy, pandas, matplotlib); nothing has to be installed on the host.

## Deployment

A Spark standalone cluster with one master and two workers (2 cores, 3 GB each) on one host, defined in
[`docker-compose.yml`](docker-compose.yml). The image is built from the [`Dockerfile`](Dockerfile).

```bash
docker compose up -d --build
docker compose exec spark-master spark-submit jobs/00_cluster_check.py   # tasks run on both workers
```

Web UIs (bound to 127.0.0.1 only, because standalone Spark has no authentication):
master <http://localhost:8090>, workers <http://localhost:8081> and <http://localhost:8082>,
running application <http://localhost:4040>.

The repository is mounted at `/app` in all containers. Jobs are submitted from the master container
(client mode); the master URL and memory settings come from [`conf/spark-defaults.conf`](conf/spark-defaults.conf).
Stop the cluster with `docker compose down`.

## Data

**EMBER 2018, feature version 2** (`ember_dataset_2018_2.tar.bz2`, 1 696 539 273 bytes,
MD5 `4548351419e305c979497e4a40463b7f`) from <https://ember.elastic.co/ember_dataset_2018_2.tar.bz2>.
The results in this repository use the copy downloaded on **2026-12-12**.
The dataset is not committed (`data/` is ignored).

```bash
bash scripts/prepare_data.sh
```

The script is idempotent (finished stages are skipped). It downloads and verifies the archive and records the
URL, MD5 and download time in `data/raw/DOWNLOAD_INFO.txt`, extracts it (9.4 GB of JSONL),
and on the cluster:

1. `jobs/01_prepare_ember.py`: keeps malicious samples with an AVClass family (388 567), normalises imports to
   `dll!function` (DLL lowercased) and writes `data/ember_malware.parquet`. Samples with imports (377 387) get a
   deterministic `sample_rank`, so the subsets `sample_rank < n` (10k ⊂ 50k ⊂ 100k ⊂ all) are nested.
2. `jobs/03_vectorize.py`: import sets to sparse binary vectors (`CountVectorizer`, no filter) in
   `data/vectors_maxdf1.parquet`.

Then prepare the inputs the experiments share (each a few minutes):

```bash
docker compose exec spark-master spark-submit jobs/02_eda.py                 # import frequencies, set sizes, families -> results/eda/
docker compose exec spark-master python3 plots/eda.py
docker compose exec spark-master spark-submit jobs/03_vectorize.py --max-df 0.1   # vectors without features in >10 % of samples
docker compose exec spark-master spark-submit jobs/04_exact_reference.py     # exact Jaccard of all pairs of 5 000 samples (recall reference)
```

## Experiments

Every experiment is one script in [`experiments/`](experiments) plus one plotting script in [`plots/`](plots).
Each script deletes its old result files first and appends one CSV row per run (raw measurements);
the plotting script computes the summary tables (mean, standard deviation over 3 repetitions) and the figures.
Keep the machine otherwise idle while a script runs, so the timings are comparable.

| | Question | Run | Plot | Time |
| --- | --- | --- | --- | --- |
| E1 | recall, runtime and shuffle vs number of hash tables (5k samples) | `bash experiments/e1_hash_tables.sh` | `plots/e1.py` | ~20 min |
| E4 | task-time distribution and runtime with / without skew handling (15k samples) | `bash experiments/e4_skew.sh` | `plots/e4.py` | ~1 h |
| E4 | effect of the frequent-feature filter on cluster quality (15k samples) | `bash experiments/e4_quality.sh` | `plots/e4.py` | ~1.5 h |
| E3 | runtime vs number of samples; speed-up vs number of executors | `bash experiments/e3_scaling.sh` | `plots/e3.py` | ~2.5 h |
| E3 | speed-up with AQE partition coalescing off | `bash experiments/e3_no_coalesce.sh` | `plots/e3.py` | ~30 min |
| E2 | clusters, purity, completeness, runtime vs threshold, CC vs LPA (all samples) | `bash experiments/e2_threshold.sh` | `plots/e2.py` | ~75 min |

Run them in this order, for example:

```bash
bash experiments/e1_hash_tables.sh
docker compose exec spark-master python3 plots/e1.py
```

Plotting scripts run in the master container (`docker compose exec spark-master python3 plots/<name>.py`) and
write next to their data in `results/<experiment>/`. `plots/e4.py` needs both E4 scripts, `plots/e3.py` draws the
coalescing-off curve only if that run exists.

**E2 needs the LSH edge list of all samples** (merged identical sets, >10 % filter, k = 5, seed 1).
`e3_scaling.sh` leaves exactly this one in `data/edges/` (its seed-1 runs go last). Without E3, create it with:

```bash
docker compose exec spark-master spark-submit jobs/05_lsh_join.py --n 400000 --tables 5 --seed 1 --max-df 0.1 --dedup --results /app/results/lsh_full
```

## Best configuration and family analysis

The best configuration is connected components at Jaccard threshold 0.7 on the E2 graph. After E2:

```bash
docker compose exec spark-master spark-submit jobs/07_evaluate.py \
    --clusters lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc lsh_maxdf0.1_n400000_k5_dedup_t0.3_cc \
    --export lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc
```

- `results/best/clusters_lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc.csv.gz`: cluster assignment of all 377 387 samples
  for the best configuration, a gzip-compressed CSV (`sha256, avclass, cluster`; clusters numbered by size,
  0 = largest). pandas and Spark read it directly; to look inside: `zcat <file> | head`.
- `results/best/cluster_sizes.csv`: number of clusters and samples per cluster-size bin.
- `results/families/families.csv`: how the 8 largest families are split among or merged into clusters
  (threshold 0.7 vs 0.3).

## Live demo

Needs the prepared data, the E4 edge lists and the best cluster assignment. The demo runs write their
measurements to `/tmp/demo` inside the container, so the committed results stay unchanged.

1. LSH join on 15 000 samples without skew handling and with AQE off (~5 min). While it runs, the Spark UI
   <http://localhost:4040> → Stages → the longest stage → Summary Metrics shows the skew: median task ~0.15 s,
   max ~230 s. It rewrites the edge list `data/edges/lsh_maxdf1_n15000_k5.parquet` left by E4 (seed 3 → seed 1); no later step reads it.

   ```bash
   docker compose exec spark-master spark-submit --conf spark.sql.adaptive.enabled=false \
       jobs/05_lsh_join.py --n 15000 --tables 5 --results /tmp/demo
   ```

2. Connected components on the edges of the same subset with skew handling (from E4, ~1 min):

   ```bash
   docker compose exec spark-master spark-submit jobs/06_cluster.py \
       --edges lsh_maxdf0.1_n15000_k5_dedup --n 15000 --threshold 0.7 --algo cc --results /tmp/demo
   ```

3. Similar samples in the cluster of one family (~40 s). It prints the family's largest cluster, its biggest
   sets of identical samples and the most similar pairs of distinct sets with the Jaccard similarity and the
   imports they share or not; the pairs go to `results/neighbours/<clusters>_<family>.csv`.

   ```bash
   docker compose exec spark-master spark-submit jobs/08_neighbours.py \
       --clusters lsh_maxdf0.1_n400000_k5_dedup_t0.7_cc --family installmonster
   ```

## Repository layout

| Path | Content |
| --- | --- |
| `docker-compose.yml`, `Dockerfile`, `conf/` | cluster deployment |
| `scripts/prepare_data.sh` | download, verification and preparation of the dataset |
| `jobs/` | Spark jobs: `01` preparation, `02` EDA, `03` vectors, `04` exact reference, `05` LSH join, `06` clustering, `07` evaluation, `08` similar samples of a family |
| `experiments/` | experiment scripts (E1–E4) |
| `plots/` | summary tables and figures from the raw measurements (`style.py` = shared look) |
| `results/` | raw measurements (`runs.csv`, `stages.csv`, `tasks.csv`), summaries, figures, best cluster assignment |
| `docs/` | technical report (`PDI_dokumentace.pdf`, LaTeX source `main.tex`, `.bib`, figures in `fig/` copied from `results/`), presentation slides (`prezentace.pdf`) |
| `data/` | dataset and intermediate Parquet files (not committed) |

The LSH join measures only the join itself (vectors are cached first). Shuffle sizes and task-time quantiles
per stage come from the driver's REST API.

## Hardware and configuration of the measurements

- Notebook with Intel Core i5-12450H (4 performance + 4 efficient cores, 12 threads), 16 GB RAM, NVMe SSD,
  Ubuntu 24.04, Docker (snap) with Compose v2.
- Cluster as in `docker-compose.yml`: 2 workers, each 2 cores / 3 GB (container limit 2 CPUs / 4 GB);
  executors 2 GB, driver 2 GB; AQE on (Spark default). The E3 executor runs use 1-core executors with 1.4 GB
  (`spark.cores.max` = 1–4).
- MinHash LSH with 5 hash tables unless stated otherwise, minimum stored Jaccard similarity 0.3;
  3 repetitions with different MinHash seeds (clustering: 3 runs of the same graph).
