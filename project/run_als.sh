#!/usr/bin/env bash
# ALS recommender (implicit ranking + explicit rating prediction) on the cluster.
#   ./run_als.sh              full data  (clean/)       -> results/als/
#   ./run_als.sh   --quick    1% sample  (clean_quick/) -> results/als_quick/
# Extra options pass through to als_recommender.py (e.g. --ranks 16,32 --eval-users 200000).
# Needs kmeans_recommender.py in the same folder (shared ranking-metric code).
# Override the cluster with SPARK_MASTER=..., the Python with PY=...
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/usr/local/python-env/py313/bin/python3}
MASTER=${SPARK_MASTER:-spark://rubens.cs.colostate.edu:30156}
LOG=als.log; [[ " $* " == *" --quick "* ]] && LOG=als_quick.log

PYSPARK_PYTHON=$PY PYSPARK_DRIVER_PYTHON=$PY \
spark-submit \
  --master "$MASTER" \
  --driver-memory 4g \
  --executor-memory 1800m \
  --conf spark.pyspark.python="$PY" \
  --conf spark.sql.shuffle.partitions=200 \
  --py-files kmeans_recommender.py \
  als_recommender.py "$@" 2>&1 | tee "$LOG"
