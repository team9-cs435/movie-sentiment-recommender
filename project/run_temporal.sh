#!/usr/bin/env bash
# Temporal "are reviews getting harsher?" analysis on the cluster.
#   ./run_temporal.sh            full data  (clean/)       -> results/temporal/
#   ./run_temporal.sh --quick    1% sample  (clean_quick/) -> results/temporal_quick/
# Extra options pass through to temporal_regression.py (e.g. --skip-user-fe, --data, --out).
# Override the cluster with SPARK_MASTER=..., the Python with PY=...
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/usr/local/python-env/py313/bin/python3}
MASTER=${SPARK_MASTER:-spark://rubens.cs.colostate.edu:30156}
LOG=temporal.log; [[ " $* " == *" --quick "* ]] && LOG=temporal_quick.log

PYSPARK_PYTHON=$PY PYSPARK_DRIVER_PYTHON=$PY \
spark-submit \
  --master "$MASTER" \
  --driver-memory 4g \
  --executor-memory 1800m \
  --conf spark.pyspark.python="$PY" \
  --conf spark.sql.shuffle.partitions=200 \
  temporal_regression.py "$@" 2>&1 | tee "$LOG"
