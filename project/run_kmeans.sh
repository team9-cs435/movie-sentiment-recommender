#!/usr/bin/env bash
# K-Means++ user clusters + recommender evaluation on the cluster.
#   ./run_kmeans.sh              full data  (clean/)       -> results/kmeans/
#   ./run_kmeans.sh   --quick    1% sample  (clean_quick/) -> results/kmeans_quick/
# Extra options pass through to kmeans_recommender.py (e.g. --k-values 4,8,16 --cutoff 2020-01-01).
# Override the cluster with SPARK_MASTER=..., the Python with PY=...
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/usr/local/python-env/py313/bin/python3}
MASTER=${SPARK_MASTER:-spark://rubens.cs.colostate.edu:30156}
LOG=kmeans.log; [[ " $* " == *" --quick "* ]] && LOG=kmeans_quick.log

PYSPARK_PYTHON=$PY PYSPARK_DRIVER_PYTHON=$PY \
spark-submit \
  --master "$MASTER" \
  --driver-memory 4g \
  --executor-memory 1800m \
  --conf spark.pyspark.python="$PY" \
  --conf spark.sql.shuffle.partitions=200 \
  kmeans_recommender.py "$@" 2>&1 | tee "$LOG"
