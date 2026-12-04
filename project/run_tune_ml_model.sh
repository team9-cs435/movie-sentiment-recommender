#!/usr/bin/env bash
# Hyper-parameter tuning for ml_model.py (ALS + sentiment LR) on the cluster.
#   ./run_tune_ml_model.sh              full data  (clean/)       -> results/ml_tuning/
#   ./run_tune_ml_model.sh   --quick    1% sample  (clean_quick/) -> results/ml_tuning_quick/
# Extra options pass through to tune_ml_model.py (e.g. --part als --als-regs 0.1,0.3).
# Override the cluster with SPARK_MASTER=..., the Python with PY=...
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/usr/local/python-env/py313/bin/python3}
MASTER=${SPARK_MASTER:-spark://rubens.cs.colostate.edu:30156}
LOG=tune_ml_model.log; [[ " $* " == *" --quick "* ]] && LOG=tune_ml_model_quick.log

PYSPARK_PYTHON=$PY PYSPARK_DRIVER_PYTHON=$PY \
spark-submit \
  --master "$MASTER" \
  --driver-memory 4g \
  --executor-memory 1800m \
  --conf spark.pyspark.python="$PY" \
  --conf spark.sql.shuffle.partitions=200 \
  tune_ml_model.py "$@" 2>&1 | tee "$LOG"
