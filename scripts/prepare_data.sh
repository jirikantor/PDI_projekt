#!/usr/bin/env bash
# Download and prepare the EMBER 2018 (feature version 2) dataset.
# Idempotent: every stage is skipped when its output already exists, so it is safe to re-run.
#
# Usage (after `docker compose up -d`): bash scripts/prepare_data.sh
#
# Author: Jiří Kantor (xkanto16)
set -euo pipefail
cd "$(dirname "$0")/.."

URL=https://ember.elastic.co/ember_dataset_2018_2.tar.bz2
MD5=4548351419e305c979497e4a40463b7f   # MD5 of the archive content
SIZE=1696539273
RAW=data/raw
ARCHIVE=$RAW/ember_dataset_2018_2.tar.bz2
INFO=$RAW/DOWNLOAD_INFO.txt

mkdir -p "$RAW"

# 1) download (resumable) and verify
if [[ ! -f $INFO ]]; then
  if [[ "$(stat -c %s "$ARCHIVE" 2>/dev/null || echo 0)" != "$SIZE" ]]; then
    echo ">> downloading $URL"
    curl -fL -C - -o "$ARCHIVE" "$URL"
  fi
  echo ">> verifying MD5"
  if [[ "$(md5sum "$ARCHIVE" | cut -d' ' -f1)" != "$MD5" ]]; then
    echo "MD5 mismatch, deleting corrupted archive - run again" >&2
    rm -f "$ARCHIVE"
    exit 1
  fi
  printf 'url=%s\nmd5=%s\nsize_bytes=%s\ndownloaded_utc=%s\n' \
    "$URL" "$MD5" "$SIZE" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$INFO"
fi
echo ">> archive OK: $(tr '\n' ' ' < "$INFO")"

# 2) extract JSONL (marker file guards against a half-finished extraction)
if [[ ! -f $RAW/.extracted ]]; then
  echo ">> extracting (single-threaded bzip2, takes a few minutes)"
  tar -xjf "$ARCHIVE" -C "$RAW"
  touch "$RAW/.extracted"
fi
echo ">> JSONL files:"
ls -l "$RAW"/ember2018/*.jsonl

# 3) JSONL -> Parquet (malicious + AVClass family) on the Spark cluster
if [[ ! -f data/ember_malware.parquet/_SUCCESS ]]; then
  echo ">> converting to Parquet on the cluster (docker compose up -d must be running)"
  docker compose exec -T spark-master spark-submit jobs/01_prepare_ember.py
fi
echo ">> data/ember_malware.parquet ready ($(du -sh data/ember_malware.parquet | cut -f1))"

# 4) feature preparation: import sets -> sparse binary vectors (baseline, no frequent-feature filter)
if [[ ! -f data/vectors_maxdf1.parquet/_SUCCESS ]]; then
  echo ">> vectorizing import sets on the cluster"
  docker compose exec -T spark-master spark-submit jobs/03_vectorize.py
fi
echo ">> data/vectors_maxdf1.parquet ready ($(du -sh data/vectors_maxdf1.parquet | cut -f1))"
