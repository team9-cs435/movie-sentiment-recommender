#!/usr/bin/env bash
# Hybrid ALS + K-Means recommender on the cluster.
#   ./run_hybrid.sh              full data  (clean/)       -> results/hybrid/
#   ./run_hybrid.sh   --quick    1% sample  (clean_quick/) -> results/hybrid_quick/
# Extra options pass through to hybrid_recommender.py (e.g. --k 8 --als-rank 32 --eval-users 200000).
# Needs kmeans_recommender.py and als_recommender.py in the same folder; --py-files ships them to the
# executors (hybrid imports als_recommender.build_index, whose RDD lambda runs there).
# To also write the files the Streamlit app serves from, add --export hdfs:///<shared dir>/serving
# (or --export-only ... to skip the evaluation and reuse the settings in results/hybrid/hybrid_metrics.json).
# Override the cluster with SPARK_MASTER=..., the Python with PY=...
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/usr/local/python-env/py313/bin/python3}
MASTER=${SPARK_MASTER:-spark://rubens.cs.colostate.edu:30156}
LOG=hybrid.log; [[ " $* " == *" --quick "* ]] && LOG=hybrid_quick.log

PYSPARK_PYTHON=$PY PYSPARK_DRIVER_PYTHON=$PY \
spark-submit \
  --master "$MASTER" \
  --driver-memory 4g \
  --executor-memory 1800m \
  --conf spark.pyspark.python="$PY" \
  --conf spark.sql.shuffle.partitions=200 \
  --py-files kmeans_recommender.py,als_recommender.py \
  hybrid_recommender.py "$@" 2>&1 | tee "$LOG"
