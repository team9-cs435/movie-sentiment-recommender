"""Check that temporal_regression.fit() gives the same answer as a plain numpy regression.

fit() never sees individual rows, only per-group sums, so this test builds a small
synthetic dataset where the true answer is known, runs both the Spark version and
a direct numpy version (row by row), and checks the slopes and clustered standard
errors agree.

Run locally (no cluster needed, ~20 s):
    PY=/usr/local/python-env/py313/bin/python3
    env -u SPARK_HOME PYSPARK_PYTHON=$PY $PY test_temporal_regression.py
(`env -u SPARK_HOME` makes pyspark use its own bundled Spark instead of the
cluster's 4.1.1 install, whose version doesn't match py313's pyspark 4.2.)
"""
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

import temporal_regression as tr


def numpy_reference(pdf, groups, xs, fe):
    """Textbook OLS + cluster-robust SEs computed row by row (slow but obviously correct)."""
    X = pdf[xs].to_numpy()
    Y = pdf["rating"].to_numpy()
    if fe:   # subtract each group's mean (= one dummy per group)
        X = X - pdf.groupby("g")[xs].transform("mean").to_numpy()
        Y = Y - pdf.groupby("g")["rating"].transform("mean").to_numpy()
    else:    # subtract the overall mean (= an intercept)
        X = X - X.mean(0)
        Y = Y - Y.mean()
    beta = np.linalg.solve(X.T @ X, X.T @ Y)
    resid = Y - X @ beta
    meat = np.zeros((len(xs), len(xs)))
    for g in range(groups):
        m = pdf["g"].to_numpy() == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    bread = np.linalg.inv(X.T @ X)
    V = bread @ meat @ bread * groups / (groups - 1)
    return beta, np.sqrt(np.diag(V))


def main():
    spark = SparkSession.builder.master("local[2]").appName("test fit").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # 300 "movies", 20K "reviews". Each movie has its own quality level (the fixed
    # effect), correlated with review time so pooled and FE slopes differ.
    rng = np.random.default_rng(0)
    G, N = 300, 20_000
    g = rng.integers(0, G, N)
    quality = rng.normal(0, 1, G)[g]
    t = rng.uniform(0, 25, N) + 0.3 * quality
    age = rng.uniform(0, 10, N)
    noise = rng.normal(0, 1, N) * (1 + 0.5 * np.abs(quality))   # heteroskedastic on purpose
    y = 3 + quality - 0.05 * t + 0.02 * age + noise
    pdf = pd.DataFrame({"g": g, "t": t, "item_age": age, "rating": y})
    sums = tr.group_sums(spark.createDataFrame(pdf), "g", ["t", "item_age"])

    for fe in (False, True):
        got = tr.fit(sums, ["t", "item_age"], fe=fe)
        beta, se = numpy_reference(pdf, G, ["t", "item_age"], fe)
        for j, x in enumerate(["t", "item_age"]):
            assert np.isclose(got["coef"][x]["slope"], beta[j], rtol=1e-6), (fe, x)
            assert np.isclose(got["coef"][x]["se_cluster"], se[j], rtol=1e-6), (fe, x)
        print(f"{'FE    ' if fe else 'pooled'} slopes {np.round(beta, 5)}  SEs {np.round(se, 5)}  OK")

    # Two regressors that differ by a constant are collinear after demeaning:
    # fit() must refuse rather than return nonsense.
    dup = tr.group_sums(spark.createDataFrame(pdf.assign(t2=pdf.t + 1)), "g", ["t", "t2"])
    assert "error" in tr.fit(dup, ["t", "t2"], fe=True)
    print("collinearity guard OK")
    spark.stop()


if __name__ == "__main__":
    main()
