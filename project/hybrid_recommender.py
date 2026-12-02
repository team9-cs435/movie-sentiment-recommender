#!/usr/bin/env python3
"""Hybrid recommender: ALS (per-user) + K-Means cluster lists (per-segment). CS435 final, team9.

Reuses the other two scripts (nothing in them is changed):
  kmeans_recommender.py  -> load / user_features / candidate_lists   (K-Means user clusters + cluster lists)
  als_recommender.py     -> fit_implicit / recommend / make_eval_users / score   (implicit ALS)

Why a hybrid? ALS needs a user's history to build a taste vector, so it is weak for users with few
positive reviews (most of them). The cluster list needs no personal history beyond the user's
cluster, so it is what we fall back on. We test two ways to combine them:

  fallback(t)  use the cluster list when the user has < t positive training reviews, else ALS.
  blend(a)     reciprocal-rank fusion of the two lists:
               score(item) = a / (rrf_k + rank_in_ALS_list) + (1 - a) / (rrf_k + rank_in_cluster_list)
               (rank-based, so ALS scores and cluster counts need no common scale).

The fallback threshold t and blend weight a are chosen on a VALIDATION period (the last --val-days
days before the cutoff) using models fit only on data before it. Final models are refit on all
training data and scored on the test period once, next to the pure ALS and pure cluster lists on the
SAME users, so the comparison is fair.

Outputs (in --out): hybrid_sweep.csv (validation), ranking_metrics.csv (test), hybrid_metrics.json
"""

import argparse
import json
import os
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from als_recommender import fit_implicit, make_eval_users, recommend, score
from kmeans_recommender import candidate_lists, load, user_features


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="hdfs:///user/wilvalen/final_project/clean")
    p.add_argument("--out", default="results/hybrid")
    p.add_argument("--quick", action="store_true", help="use <data>_quick (1%% sample), write <out>_quick")
    p.add_argument("--local", action="store_true")
    p.add_argument("--cutoff", default="2020-01-01", help="keep equal to the K-Means and ALS runs")
    p.add_argument("--val-days", type=int, default=365)
    p.add_argument("--k", type=int, default=8, help="K-Means clusters (take the best k from the K-Means sweep)")
    p.add_argument("--min-train-reviews", type=int, default=3, help="min reviews to be used in the K-Means fit")
    p.add_argument("--cluster-list", default="popular_recent", choices=["top_rated", "popular", "popular_recent"])
    p.add_argument("--als-rank", type=int, default=32)
    p.add_argument("--als-reg", type=float, default=0.1)
    p.add_argument("--als-alpha", type=float, default=20.0)
    p.add_argument("--max-iter", type=int, default=10)
    p.add_argument("--fallback-values", default="1,2,3,5", help="thresholds t to try (use cluster if n_pos < t)")
    p.add_argument("--alphas", default="0.3,0.5,0.7,0.9", help="blend weights on ALS to try")
    p.add_argument("--rrf-k", type=float, default=10.0, help="rank-fusion smoothing constant")
    p.add_argument("--topk", default="5,10,20")
    p.add_argument("--candidates", type=int, default=150)
    p.add_argument("--prior", type=float, default=20.0)
    p.add_argument("--eval-users", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def prepare(fit, holdout, items, as_of, args):
    """Fit K-Means + ALS on `fit`; return one row per eval user with both ranked lists (seen removed)."""
    gm = fit.agg(F.avg("rating")).first()[0]
    recent_from = (pd.Timestamp(as_of) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")

    # --- K-Means user clusters (same features / scaling as kmeans_recommender)
    users, feats = user_features(fit, items, as_of)
    users = VectorAssembler(inputCols=feats, outputCol="raw").transform(users)
    fit_set = users.filter(F.col("n_train") >= args.min_train_reviews)
    scaler = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(fit_set)
    users = scaler.transform(users)
    model_km = KMeans(k=args.k, featuresCol="features", predictionCol="cluster", initMode="k-means||",
                      maxIter=40, seed=args.seed).fit(scaler.transform(fit_set))
    assign = model_km.transform(users.select("reviewer_id", "features")).select("reviewer_id", "cluster")
    clist = candidate_lists(fit.join(assign, "reviewer_id"), "cluster", args.candidates, args.prior, gm,
                            recent_from)[args.cluster_list].withColumnRenamed("cands", "ccands")

    eval_users = make_eval_users(fit, holdout, args.eval_users, args.seed)
    model_als, uidx, iidx = fit_implicit(fit, args.als_rank, args.als_reg, args.als_alpha, args.max_iter,
                                         args.seed, 1)
    with_als = recommend(model_als, uidx, iidx, eval_users, args.candidates, args.candidates)

    n_pos = fit.filter("pos = 1").groupBy("reviewer_id").agg(F.count("*").alias("n_pos"))
    df = (with_als.join(assign, "reviewer_id", "left").join(F.broadcast(clist), "cluster", "left")
          .join(n_pos, "reviewer_id", "left")
          .select("reviewer_id", "segment", "rel", "seen",
                  F.coalesce("n_pos", F.lit(0)).alias("n_pos"),
                  F.array_except(F.coalesce("cands", F.array().cast("array<string>")), F.col("seen")).alias("a"),
                  F.array_except(F.coalesce("ccands", F.array().cast("array<string>")), F.col("seen")).alias("c"))
          .persist(StorageLevel.MEMORY_AND_DISK))
    df.count()
    return df, model_km


def blend(alpha, rrf_k, kmax):
    """Reciprocal-rank fusion of ALS list `a` and cluster list `c` -> top-kmax ids."""
    sc = (f"IF(array_position(a, x) = 0, 0D, {alpha}D / ({rrf_k}D + array_position(a, x))) + "
          f"IF(array_position(c, x) = 0, 0D, {1 - alpha}D / ({rrf_k}D + array_position(c, x)))")
    return F.expr(f"slice(transform(sort_array(transform(array_distinct(concat(a, c)), "
                  f"x -> struct(({sc}) AS s, x AS id)), false), y -> y.id), 1, {kmax})")


def variants(args, kmax):
    """name -> expression giving the final top-kmax list."""
    out = {"als_only": F.slice("a", 1, kmax), "cluster_only": F.slice("c", 1, kmax)}
    for t in [int(v) for v in args.fallback_values.split(",")]:
        out[f"hybrid_fallback_t{t}"] = F.slice(
            F.when((F.col("n_pos") < t) | (F.size("a") == 0), F.col("c")).otherwise(F.col("a")), 1, kmax)
    for a in [float(v) for v in args.alphas.split(",")]:
        out[f"hybrid_blend_a{a}"] = blend(a, args.rrf_k, kmax)
    return out


def main():
    args = parse_args()
    data = args.data.rstrip("/") + ("_quick" if args.quick and not args.data.endswith("_quick") else "")
    out = args.out + ("_quick" if args.quick and not args.out.endswith("_quick") else "")
    os.makedirs(out, exist_ok=True)
    ks = [int(k) for k in args.topk.split(",")]
    kmax = max(ks)
    assert args.candidates > kmax

    builder = SparkSession.builder.appName("CS435 Final - hybrid recommender")
    if args.local:
        builder = builder.master("local[*]").config("spark.driver.memory", "4g")
    spark = builder.config("spark.ui.showConsoleProgress", "false").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    t_start, timings = time.time(), {}
    info = {"data": data, "cutoff": args.cutoff, "k": args.k, "cluster_list": args.cluster_list,
            "als_rank": args.als_rank, "als_regParam": args.als_reg}

    def lap(name, t):
        timings[name] = round(time.time() - t, 1)
        print(f"[{timings[name]:7.1f}s] {name}", flush=True)
        return time.time()

    t = time.time()
    reviews, items = load(spark, data, args.cutoff)
    train = reviews.filter("is_train").persist(StorageLevel.MEMORY_AND_DISK)
    test = reviews.filter(~F.col("is_train"))
    val_start = (pd.Timestamp(args.cutoff) - pd.Timedelta(days=args.val_days)).strftime("%Y-%m-%d")
    vs = F.lit(val_start).cast("timestamp")
    fit_tr, val = train.filter(F.col("review_ts") < vs), train.filter(F.col("review_ts") >= vs)
    info["validation_start"] = val_start
    t = lap("load + split", t)

    vdf, _ = prepare(fit_tr, val, items, val_start, args)
    info["val_users"] = vdf.count()
    rows = []
    for name, expr in variants(args, kmax).items():
        res, cov = score(vdf.withColumn("recs", expr), name, ks)
        r = res[res.segment == "all"].iloc[0]
        rows.append({"method": name, **{c: r[c] for c in ["precision@10", "recall@10", "ndcg@10", "hit@10"]},
                     "coverage_items@10": cov.get("coverage_items@10")})
        print(f"   val {name:<24} NDCG@10={r['ndcg@10']:.4f} P@10={r['precision@10']:.4f}", flush=True)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(f"{out}/hybrid_sweep.csv", index=False)
    vdf.unpersist()
    best_fb = sweep[sweep.method.str.startswith("hybrid_fallback")].sort_values("ndcg@10", ascending=False).iloc[0].method
    best_bl = sweep[sweep.method.str.startswith("hybrid_blend")].sort_values("ndcg@10", ascending=False).iloc[0].method
    info.update(best_fallback=best_fb, best_blend=best_bl)
    t = lap("validation (fit on pre-validation data)", t)

    tdf, _ = prepare(train, test, items, args.cutoff, args)
    info["eval_users"] = tdf.count()
    allv = variants(args, kmax)
    keep = ["als_only", "cluster_only", best_fb, best_bl]
    rows, covs = [], []
    for name in keep:
        res, cov = score(tdf.withColumn("recs", allv[name]), name, ks)
        rows.append(res.assign(k=args.k))
        covs.append({**cov, "method": name})
    metrics = pd.concat(rows).merge(pd.DataFrame(covs), on="method", how="left")
    metrics.to_csv(f"{out}/ranking_metrics.csv", index=False)
    t = lap("test evaluation", t)

    timings["total"] = round(time.time() - t_start, 1)
    info["seconds"] = timings
    with open(f"{out}/hybrid_metrics.json", "w") as f:
        json.dump(info, f, indent=2, default=float)
    print("\n" + json.dumps({k: v for k, v in info.items() if k != "seconds"}, indent=1, default=float))
    print("\nValidation:\n" + sweep.to_string(index=False))
    print("\nTest (chosen settings):")
    print(metrics[["method", "segment", "users", "precision@10", "recall@10", "ndcg@10", "hit@10"]]
          .sort_values(["segment", "method"]).to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
