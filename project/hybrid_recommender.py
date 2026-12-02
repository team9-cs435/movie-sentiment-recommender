#!/usr/bin/env python3
"""Hybrid recommender: ALS (per-user) + K-Means cluster lists (per-segment). CS435 final, team9.

Reuses the other two scripts (nothing in them is changed):
  kmeans_recommender.py  -> load / user_features / candidate_lists   (K-Means user clusters + cluster lists)
  als_recommender.py     -> fit_implicit / recommend / make_eval_users / score   (implicit ALS)

Why a hybrid? ALS needs a user's history to build a taste vector, so it is weak for users with few
positive reviews (most of them). The cluster list needs no personal history beyond the user's
cluster, so it is a sensible fallback. We test two ways to combine them:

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
    p.add_argument("--als-rank", type=int, default=0,
                   help="0 = use the rank ALS selected (reads <als-results>/als_metrics.json), else 32")
    p.add_argument("--als-results", default="results/als", help="where run_als.sh wrote its results")
    p.add_argument("--blend-depth", type=int, default=50, help="list length used in the rank-fusion blend")
    p.add_argument("--val-users", type=int, default=50000, help="validation users sampled (0 = all)")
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


def prepare(fit, holdout, items, as_of, args, n_users):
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

    # --- ALS lists for the eval users
    eval_users = make_eval_users(fit, holdout, n_users, args.seed)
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
          # the blend only needs the head of each list: trimming makes it much cheaper
          .withColumn("ab", F.slice("a", 1, args.blend_depth))
          .withColumn("cb", F.slice("c", 1, args.blend_depth))
          .persist(StorageLevel.MEMORY_AND_DISK))
    df.count()
    return df, model_km


def blend(alpha, rrf_k, kmax):
    """Reciprocal-rank fusion of the (trimmed) ALS list `ab` and cluster list `cb` -> top-kmax ids."""
    sc = (f"IF(array_position(ab, x) = 0, 0D, {alpha}D / ({rrf_k}D + array_position(ab, x))) + "
          f"IF(array_position(cb, x) = 0, 0D, {1 - alpha}D / ({rrf_k}D + array_position(cb, x)))")
    return F.expr(f"slice(transform(sort_array(transform(array_distinct(concat(ab, cb)), "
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

    if args.als_rank == 0:                      # same ALS model as als_recommender.py selected
        d = args.als_results + ("_quick" if args.quick and not args.als_results.endswith("_quick") else "")
        path = f"{d}/als_metrics.json"
        if os.path.exists(path):
            sel = json.load(open(path))
            args.als_rank, args.als_reg = int(sel["best_rank"]), float(sel["best_regParam"])
            print(f"using ALS rank={args.als_rank} regParam={args.als_reg} from {path}", flush=True)
        else:
            args.als_rank = 32
            print(f"{path} not found; using --als-rank 32", flush=True)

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

    # ---- choose fallback threshold and blend weight on the validation period
    vdf, _ = prepare(fit_tr, val, items, val_start, args, args.val_users)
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

    # ---- refit on all training data, score on test once
    tdf, _ = prepare(train, test, items, args.cutoff, args, args.eval_users)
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
