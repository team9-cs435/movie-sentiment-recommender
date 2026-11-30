"""Research question: do movie/TV reviews get harsher over time?

Reads the cleaned Parquet from preprocess.py and writes small CSV tables plus a
metrics JSON (no plots: run plot_temporal.py on the output for figures).

  1. Descriptive trends: mean rating / star shares by review year and month, by item
     age (years since the item's first Amazon review, known for every item), by
     release year and release-based age (known for ~42% of reviews), a cohort
     matrix (item first-review year x review year), and the item-demeaned rating
     by year (window function over each movie), i.e. the within-product trend.
  2. Trend tests on the yearly means: OLS and n-weighted LS slope, Kendall's tau.
  3. Review-level linear regressions over all rows, fit in Spark from per-group
     sufficient statistics (nothing row-level is collected):
        pooled OLS               rating ~ x
        product fixed effects    rating ~ x | movie_id    ("controlling for each product")
        user fixed effects       rating ~ x | reviewer_id
     with standard errors clustered on the fixed-effect group (movie for pooled).
     x = review time and/or item age. Within one product, review time and item age
     differ by a constant, so the product-FE model has a single slope that answers
     both; pooled and user-FE models can separate the two.

Usage (cluster):  ./run_temporal.sh [--quick]
Usage (local):    python temporal_regression.py --data file:///path/clean_quick --out results/temporal_quick --local
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from scipy import stats as sstats

YEAR_SECONDS = 365.25 * 86400
T0 = "1996-01-01"           # review time is measured in years since this date
MIN_YEAR_N = 1000           # yearly-mean trend tests ignore the tiny early years


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="hdfs:///user/wilvalen/final_project/clean",
                   help="output dir of preprocess.py (holds reviews/ and items/)")
    p.add_argument("--out", default="results/temporal", help="local dir for CSV/JSON results")
    p.add_argument("--quick", action="store_true", help="use <data>_quick (1%% sample), write <out>_quick")
    p.add_argument("--local", action="store_true", help="run with master local[*]")
    p.add_argument("--skip-user-fe", action="store_true",
                   help="skip the user fixed-effects models (6.5M groups; the slowest step)")
    return p.parse_args()


# --------------------------------------------------------------------------- data

def load(spark, data):
    r = spark.read.parquet(f"{data}/reviews")
    items = spark.read.parquet(f"{data}/items").select("movie_id", "first_review_date",
                                                      "first_review_year", "release_year_source")
    df = (r.join(items, "movie_id", "left")
          .withColumn("t", (F.unix_timestamp("review_ts") - F.unix_timestamp(F.lit(T0).cast("timestamp")))
                      / F.lit(YEAR_SECONDS))
          .withColumn("item_age", F.datediff("review_date", "first_review_date") / F.lit(365.25))
          # negative release-based ages are pre-orders or DVD editions dated after the review
          .withColumn("release_age", F.when(F.col("product_age_years") >= 0,
                                            F.col("product_age_years").cast("double")))
          .withColumn("star1", (F.col("rating") == 1).cast("double"))
          .withColumn("star5", (F.col("rating") == 5).cast("double"))
          .withColumn("verified", F.col("verified_purchase").cast("double"))
          # within-product view: each review's rating minus its movie's mean rating
          .withColumn("item_mean", F.avg("rating").over(Window.partitionBy("movie_id")))
          .withColumn("rating_dm", F.col("rating") - F.col("item_mean")))
    return df.select("reviewer_id", "movie_id", "rating", "sentiment", "star1", "star5", "verified",
                     "verified_purchase", "review_year", "review_year_month", "t", "item_age",
                     "first_review_year", "release_year", "release_year_source", "release_age",
                     "rating_dm")


def describe(df, keys, extra=()):
    """Group-level summary of ratings; small result, returned as pandas."""
    aggs = [F.count("*").alias("n"), F.avg("rating").alias("mean_rating"),
            F.stddev("rating").alias("sd_rating"), F.avg("star1").alias("share_1star"),
            F.avg("star5").alias("share_5star"), F.avg("sentiment").alias("share_positive"),
            F.avg("verified").alias("share_verified"), *extra]
    return df.groupBy(*keys).agg(*aggs).orderBy(*keys).toPandas()


# ------------------------------------------------------------------ regressions
#
# Why not just use Spark MLlib's LinearRegression?
#   1. MLlib gives no *clustered* standard errors. Reviews of the same movie (or by
#      the same user) are not independent, so ordinary SEs would be far too small.
#   2. A "fixed effect" per movie means one dummy variable per movie (~750K of
#      them), which is far too many columns to fit directly.
#
# The trick: linear regression only needs a handful of sums (n, sum x, sum y,
# sum x*x, sum x*y). So we compute those sums once per movie (or per user) with a
# single Spark groupBy, then add them up. That gives us everything we need for:
#   - pooled OLS: one line through all 17M reviews;
#   - fixed effects (FE): compare each review only to *other reviews of the same
#     movie* by subtracting the movie's own average first ("demeaning"). The slope
#     then answers: "for a given title, do later reviews rate it lower?";
#   - clustered SEs: one "score" number per group, also computed from the sums.
# Only a few numbers per regression ever reach the driver, never row-level data.

def _sq(a, b):
    """Column-name suffix for the x_a * x_b cross-product (order-independent)."""
    return f"{a}_{b}" if a <= b else f"{b}_{a}"


def group_sums(df, group, xs, y="rating"):
    """Per-group "sufficient statistics" for a linear regression.

    For every group (e.g. every movie_id) returns one row with:
      n        number of reviews in the group
      sy, syy  sum of y and of y^2
      sx_a     sum of regressor a
      sxy_a    sum of a*y
      sxx_a_b  sum of a*b, for each pair of regressors
    These sums are all a regression needs (see fit()). Rows with a null y or x
    are dropped first, like a regression library would do.
    """
    aggs = [F.count("*").alias("n"), F.sum(y).alias("sy"), F.sum(F.col(y) * F.col(y)).alias("syy")]
    for i, a in enumerate(xs):
        aggs += [F.sum(a).alias(f"sx_{a}"), F.sum(F.col(a) * F.col(y)).alias(f"sxy_{a}")]
        for b in xs[i:]:
            aggs.append(F.sum(F.col(a) * F.col(b)).alias(f"sxx_{_sq(a, b)}"))
    sub = df.filter(F.col(y).isNotNull())
    for a in xs:
        sub = sub.filter(F.col(a).isNotNull())
    return sub.groupBy(group).agg(*aggs)


def fit(gs, xs, fe):
    """Linear regression of y on xs from group sums, cluster-robust SEs by group.

    fe=True absorbs a fixed effect per group (within estimator); fe=False is pooled
    OLS with an intercept. By Frisch-Waugh-Lovell both reduce to regressing demeaned
    y on demeaned x, so each group's score is  s_g = Sxy_g - Sxx_g @ beta,  where the
    S are deviations from group means (fe) or from the global mean (pooled).
    """
    # Column handles into the per-group sums table `gs`
    n, sy = F.col("n"), F.col("sy")
    sx = {a: F.col(f"sx_{a}") for a in xs}
    sxy = {a: F.col(f"sxy_{a}") for a in xs}
    sxx = {(a, b): F.col(f"sxx_{_sq(a, b)}") for a in xs for b in xs}

    # ---- Pass 1: add up the per-group sums into grand totals (one Spark job).
    tot_exprs = [F.sum("n").alias("N"), F.count("*").alias("G"), F.sum("sy").alias("Sy"),
                 F.sum((n > 1).cast("long")).alias("G_multi")]
    tot_exprs += [F.sum(c).alias(f"S{a}") for a, c in sx.items()]
    tot_exprs += [F.sum(c).alias(f"Sxy{a}") for a, c in sxy.items()]
    tot_exprs += [F.sum(c).alias(f"Sxx{a}|{b}") for (a, b), c in sxx.items()]
    if fe:
        # Demeaning inside each group: sum((x - xbar_g)(y - ybar_g)) over a group
        # equals sxy - sx*sy/n. These are the "- sx*sy/n" parts, summed over groups.
        tot_exprs += [F.sum(sx[a] * sy / n).alias(f"Wxy{a}") for a in xs]
        tot_exprs += [F.sum(sx[a] * sx[b] / n).alias(f"Wxx{a}|{b}") for a in xs for b in xs]
    T = gs.agg(*tot_exprs).first().asDict()
    N, G = T["N"], T["G"]
    if not N:
        return None

    # ---- Solve the normal equations  A @ beta = c  on the driver (A is only k x k).
    # A = sum of squared deviations of x, c = sum of x-y cross-deviations.
    # In one dimension this is just the textbook  slope = Sxy / Sxx.
    mx = {a: T[f"S{a}"] / N for a in xs}
    my = T["Sy"] / N
    if fe:
        A = np.array([[T[f"Sxx{a}|{b}"] - T[f"Wxx{a}|{b}"] for b in xs] for a in xs])
        c = np.array([T[f"Sxy{a}"] - T[f"Wxy{a}"] for a in xs])
    else:
        A = np.array([[T[f"Sxx{a}|{b}"] - N * mx[a] * mx[b] for b in xs] for a in xs])
        c = np.array([T[f"Sxy{a}"] - N * mx[a] * my for a in xs])
    # Example: within one movie, review time and item age always differ by the same
    # constant, so after demeaning they are identical columns and A is singular.
    if np.linalg.cond(A) > 1e12:
        return {"error": "regressors collinear within groups", "N": N, "G": G}
    beta = np.linalg.solve(A, c)

    # ---- Pass 2: clustered standard errors (the "sandwich" formula).
    # Each group's score s_g = sum over its reviews of (x deviation * residual).
    # Expanding the residual (y - x*beta) shows s_g = dxy - dxx @ beta, again just
    # from the group's sums. Var(beta) = A^-1 (sum_g s_g s_g') A^-1. Because whole
    # groups are treated as the unit of independence, reviews of the same movie
    # are allowed to be correlated.
    if fe:
        dxy = {a: sxy[a] - sx[a] * sy / n for a in xs}
        dxx = {(a, b): sxx[(a, b)] - sx[a] * sx[b] / n for a in xs for b in xs}
    else:
        dxy = {a: sxy[a] - sx[a] * my - sy * mx[a] + n * mx[a] * my for a in xs}
        dxx = {(a, b): sxx[(a, b)] - sx[a] * mx[b] - sx[b] * mx[a] + n * mx[a] * mx[b]
               for a in xs for b in xs}
    score = {a: dxy[a] - sum(dxx[(a, b)] * F.lit(float(beta[j])) for j, b in enumerate(xs)) for a in xs}
    M = gs.agg(*[F.sum(score[a] * score[b]).alias(f"{a}|{b}") for a in xs for b in xs]).first()
    M = np.array([[M[f"{a}|{b}"] for b in xs] for a in xs])

    # Small-sample correction G/(G-1), as in Stata/statsmodels cluster-robust SEs.
    # For FE, single-review groups carry no within-group information, so we count
    # only groups with 2+ reviews.
    Ainv = np.linalg.inv(A)
    dof_g = T["G_multi"] if fe else G
    V = Ainv @ M @ Ainv * (dof_g / max(dof_g - 1, 1))
    se = np.sqrt(np.diag(V))
    out = {"N": int(N), "groups": int(G), "groups_with_2plus": int(T["G_multi"]),
           "mean_rating": my, "x_means": mx, "coef": {}}
    for j, a in enumerate(xs):
        z = beta[j] / se[j]
        out["coef"][a] = {"slope": beta[j], "se_cluster": se[j], "z": z,
                          "p": 2 * sstats.norm.sf(abs(z)),
                          "ci95": [beta[j] - 1.96 * se[j], beta[j] + 1.96 * se[j]],
                          "stars_per_decade": 10 * beta[j]}
    return out


def yearly_trend(tab, x="review_year", y="mean_rating"):
    """Slope tests on yearly means (years with >= MIN_YEAR_N reviews).

    This is the simple version of the proposal's test: one point per year, fit a
    line, check whether the slope differs from 0. Three variants:
      ols          every year counts equally
      wls_by_n     years weighted by review count (2016 has 3.5M reviews, 1999 15K)
      kendall_tau  non-parametric: does y tend to go down as the year goes up?
                   Robust to the curve not being a straight line.
    Only ~26 points, so these p-values are honest but low-powered.
    """
    t = tab[(tab["n"] >= MIN_YEAR_N) & tab[x].notna()]
    if len(t) < 3:
        return None
    xv, yv, w = t[x].to_numpy(float), t[y].to_numpy(float), t["n"].to_numpy(float)
    ols = sstats.linregress(xv, yv)
    X = np.column_stack([np.ones_like(xv), xv])
    W = np.diag(w / w.mean())
    b = np.linalg.solve(X.T @ W @ X, X.T @ W @ yv)
    resid = yv - X @ b
    s2 = (resid @ W @ resid) / (len(t) - 2)
    se_w = np.sqrt(s2 * np.linalg.inv(X.T @ W @ X)[1, 1])
    p_w = 2 * sstats.t.sf(abs(b[1] / se_w), len(t) - 2)
    tau = sstats.kendalltau(xv, yv)
    return {"years": [int(t[x].min()), int(t[x].max())], "n_points": len(t),
            "ols": {"slope": ols.slope, "se": ols.stderr, "p": ols.pvalue, "r2": ols.rvalue ** 2},
            "wls_by_n": {"slope": b[1], "se": se_w, "p": p_w},
            "kendall_tau": {"tau": tau.statistic, "p": tau.pvalue}}


# ------------------------------------------------------------------------- main

def main():
    args = parse_args()
    data = args.data.rstrip("/") + ("_quick" if args.quick and not args.data.endswith("_quick") else "")
    out = args.out + ("_quick" if args.quick and not args.out.endswith("_quick") else "")
    os.makedirs(out, exist_ok=True)

    builder = SparkSession.builder.appName("CS435 Final - temporal analysis")
    if args.local:
        builder = builder.master("local[*]").config("spark.driver.memory", "4g")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    t_start = time.time()
    timings = {}

    def lap(name, t):
        timings[name] = round(time.time() - t, 1)
        print(f"[{timings[name]:7.1f}s] {name}", flush=True)
        return time.time()

    df = load(spark, data).persist(StorageLevel.MEMORY_AND_DISK)
    t = time.time()
    n_total = df.count()
    t = lap("load + persist", t)

    # ---- 1. descriptive tables
    tabs = {}
    tabs["by_review_year"] = describe(df, ["review_year"],
                                      [F.avg("rating_dm").alias("mean_rating_minus_item_mean")])
    tabs["by_review_month"] = describe(df, ["review_year_month"])
    tabs["by_review_year_verified"] = describe(df, ["review_year", "verified_purchase"])
    tabs["by_item_age"] = describe(df.withColumn("item_age_years", F.floor("item_age").cast("int")),
                                   ["item_age_years"], [F.avg("rating_dm").alias("mean_rating_minus_item_mean")])
    tabs["by_first_review_year"] = describe(df, ["first_review_year"])
    tabs["cohort_first_x_review_year"] = describe(df, ["first_review_year", "review_year"])
    rel = df.filter(F.col("release_year").isNotNull())
    tabs["by_release_year"] = describe(rel, ["release_year"])
    tabs["by_release_year_source"] = describe(rel, ["release_year", "release_year_source"])
    tabs["by_release_age"] = describe(
        rel.filter(F.col("release_age").isNotNull())
           .withColumn("release_age_years", F.least(F.col("release_age"), F.lit(80.0)).cast("int")),
        ["release_age_years"])
    for name, tab in tabs.items():
        tab.to_csv(f"{out}/{name}.csv", index=False)
    t = lap("descriptive tables", t)

    # ---- 2. trend tests on yearly means
    yr = tabs["by_review_year"]
    trends = {
        "mean_rating_by_review_year": yearly_trend(yr),
        "share_1star_by_review_year": yearly_trend(yr, y="share_1star"),
        "share_5star_by_review_year": yearly_trend(yr, y="share_5star"),
        "item_demeaned_rating_by_review_year": yearly_trend(yr, y="mean_rating_minus_item_mean"),
        "mean_rating_by_first_review_year": yearly_trend(tabs["by_first_review_year"], x="first_review_year"),
        "mean_rating_by_release_year": yearly_trend(tabs["by_release_year"], x="release_year"),
    }
    t = lap("yearly trend tests", t)

    # ---- 3. review-level regressions (x in years: t = review time, item_age, release_age)
    reg = {}
    gm = group_sums(df, "movie_id", ["t", "item_age"]).persist(StorageLevel.MEMORY_AND_DISK)
    reg["pooled: rating ~ review_time"] = fit(gm, ["t"], fe=False)
    reg["pooled: rating ~ item_age"] = fit(gm, ["item_age"], fe=False)
    reg["pooled: rating ~ review_time + item_age"] = fit(gm, ["t", "item_age"], fe=False)
    reg["product FE: rating ~ review_time | movie"] = fit(gm, ["t"], fe=True)
    gm.unpersist()
    t = lap("movie-grouped regressions", t)

    ver = df.filter("verified_purchase")
    gv = group_sums(ver, "movie_id", ["t"]).persist(StorageLevel.MEMORY_AND_DISK)
    reg["verified only, pooled: rating ~ review_time"] = fit(gv, ["t"], fe=False)
    reg["verified only, product FE: rating ~ review_time | movie"] = fit(gv, ["t"], fe=True)
    gv.unpersist()

    gr = group_sums(df.filter(F.col("release_age").isNotNull()), "movie_id",
                    ["t", "release_age"]).persist(StorageLevel.MEMORY_AND_DISK)
    reg["release-year subset, pooled: rating ~ release_age"] = fit(gr, ["release_age"], fe=False)
    reg["release-year subset, pooled: rating ~ review_time + release_age"] = fit(gr, ["t", "release_age"], fe=False)
    reg["release-year subset, product FE: rating ~ review_time | movie"] = fit(gr, ["t"], fe=True)
    gr.unpersist()
    gp = group_sums(df.filter((F.col("release_year_source") == "prime_video_year")
                              & F.col("release_age").isNotNull()), "movie_id", ["t", "release_age"])
    reg["prime video (original release year), pooled: rating ~ review_time + release_age"] = \
        fit(gp, ["t", "release_age"], fe=False)
    t = lap("robustness regressions", t)

    if not args.skip_user_fe:
        gu = group_sums(df, "reviewer_id", ["t", "item_age"]).persist(StorageLevel.MEMORY_AND_DISK)
        reg["user FE: rating ~ review_time | user"] = fit(gu, ["t"], fe=True)
        reg["user FE: rating ~ review_time + item_age | user"] = fit(gu, ["t", "item_age"], fe=True)
        gu.unpersist()
        t = lap("user fixed-effects regressions", t)

    df.unpersist()
    timings["total"] = round(time.time() - t_start, 1)
    metrics = {"data": data, "n_reviews": n_total, "time_origin": T0,
               "units": "slope = change in mean star rating per year of x",
               "yearly_trend_tests": trends, "regressions": reg, "seconds": timings}
    with open(f"{out}/temporal_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    # compact console summary
    print(f"\n{n_total:,} reviews -> {out}/")
    for name, r in reg.items():
        if r and "coef" in r:
            co = "  ".join(f"{a}: {v['slope']:+.4f} ({v['se_cluster']:.4f}) p={v['p']:.2g}"
                           for a, v in r["coef"].items())
            print(f"  {name:<80} N={r['N']:>10,}  {co}")
        else:
            print(f"  {name:<80} {r}")
    spark.stop()


if __name__ == "__main__":
    main()
