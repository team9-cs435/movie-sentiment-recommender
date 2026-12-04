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

Serving export for the Streamlit app (--export DIR, usually on HDFS). After the evaluation, the method
with the best validation NDCG@10 (ALS only, cluster only, the best fallback or the best blend) is
refit on ALL reviews, train and test, because the app should know everything, and written to DIR:
  user_clusters/   reviewer_id, cluster              } sorted by reviewer_id, so looking up one
  user_stats/      reviewer_id, n_pos, seen[]        } user only reads a small part of the files
  user_index/      reviewer_id, user_idx             } (ALS ids)
  item_index/      movie_id, item_idx
  als_model/       implicit ALS model (pyspark.ml.recommendation.ALSModel)
  cluster_lists/   cluster, rank, movie_id           the per-cluster --cluster-list ranking
  popular_list/    rank, movie_id                    the same ranking over everyone (new profiles)
  hybrid_config/   one JSON line: which method, its t or alpha, rrf_k, blend_depth, k, ALS settings
--export-only skips the evaluation and reuses the choice saved in <out>/hybrid_metrics.json.
model_loader.py reads these files to serve recommendations.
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
    p.add_argument("--export", default=None,
                   help="also write the serving files for the app here (e.g. hdfs:///TermProject/serving)")
    p.add_argument("--export-only", action="store_true",
                   help="skip the evaluation; export with the settings saved in <out>/hybrid_metrics.json")
    p.add_argument("--popular-size", type=int, default=1000,
                   help="length of the everyone-list for new profiles (long enough to filter by genre)")
    p.add_argument("--export-partitions", type=int, default=32, help="files per per-user export table")
    args = p.parse_args()
    if args.export_only and not args.export:
        p.error("--export-only needs --export DIR")
    return args


def cluster_users(fit, items, as_of, args):
    """K-Means user clusters (same features / scaling as kmeans_recommender) on the reviews in `fit`.
    Returns (assign: reviewer_id -> cluster, KMeans model, global mean rating, start of the 'recent' year)."""
    gm = fit.agg(F.avg("rating")).first()[0]
    recent_from = (pd.Timestamp(as_of) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    users, feats = user_features(fit, items, as_of)
    users = VectorAssembler(inputCols=feats, outputCol="raw").transform(users)
    fit_set = users.filter(F.col("n_train") >= args.min_train_reviews)
    scaler = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(fit_set)
    users = scaler.transform(users)
    model_km = KMeans(k=args.k, featuresCol="features", predictionCol="cluster", initMode="k-means||",
                      maxIter=40, seed=args.seed).fit(scaler.transform(fit_set))
    assign = model_km.transform(users.select("reviewer_id", "features")).select("reviewer_id", "cluster")
    return assign, model_km, gm, recent_from


def prepare(fit, holdout, items, as_of, args, n_users):
    """Fit K-Means + ALS on `fit`; return one row per eval user with both ranked lists (seen removed)."""
    assign, model_km, gm, recent_from = cluster_users(fit, items, as_of, args)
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


def parse_variant(name):
    """'hybrid_fallback_t3' -> {'method': 'fallback', 't': 3}; 'hybrid_blend_a0.7' -> {'method': 'blend',
    'alpha': 0.7}; 'als_only' / 'cluster_only' -> {'method': name}."""
    if name.startswith("hybrid_fallback_t"):
        return {"method": "fallback", "t": int(name[len("hybrid_fallback_t"):])}
    if name.startswith("hybrid_blend_a"):
        return {"method": "blend", "alpha": float(name[len("hybrid_blend_a"):])}
    return {"method": name}


def export_serving(reviews, items, args, variant, dest):
    """Refit the chosen hybrid on ALL reviews and write the files model_loader.py serves from."""
    spark = reviews.sparkSession
    dest = dest.rstrip("/")
    last = reviews.agg(F.max("review_ts")).first()[0]
    as_of = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    everything = reviews.persist(StorageLevel.MEMORY_AND_DISK)

    assign, _, gm, recent_from = cluster_users(everything, items, as_of, args)
    assign = assign.persist(StorageLevel.MEMORY_AND_DISK)
    lists = candidate_lists(everything.join(assign, "reviewer_id"), "cluster", args.candidates, args.prior,
                            gm, recent_from)[args.cluster_list]
    popular = candidate_lists(everything.withColumn("everyone", F.lit(0)), "everyone", args.popular_size,
                              args.prior, gm, recent_from)[args.cluster_list]
    model, uidx, iidx = fit_implicit(everything, args.als_rank, args.als_reg, args.als_alpha, args.max_iter,
                                     args.seed, 1)
    stats = everything.groupBy("reviewer_id").agg(F.sum("pos").alias("n_pos"),
                                                   F.collect_set("movie_id").alias("seen"))

    def by_user(df):            # range-partitioned + sorted: Parquet min/max stats then skip most files
        return df.repartitionByRange(args.export_partitions, "reviewer_id").sortWithinPartitions("reviewer_id")

    def ranked(df, *keys):      # ordered id array -> one row per (keys..., rank, movie_id)
        return (df.select(*keys, F.posexplode("cands").alias("pos", "movie_id"))
                .select(*keys, (F.col("pos") + 1).alias("rank"), "movie_id"))

    def write(df, name):
        df.write.mode("overwrite").parquet(f"{dest}/{name}")

    write(by_user(assign), "user_clusters")
    write(by_user(stats), "user_stats")
    write(by_user(uidx), "user_index")
    write(iidx, "item_index")
    write(ranked(lists, "cluster"), "cluster_lists")
    write(ranked(popular), "popular_list")
    model.write().overwrite().save(f"{dest}/als_model")

    cfg = {**parse_variant(variant), "variant": variant, "rrf_k": args.rrf_k, "blend_depth": args.blend_depth,
           "candidates": args.candidates, "k": args.k, "cluster_list": args.cluster_list,
           "als_rank": args.als_rank, "als_regParam": args.als_reg, "as_of": as_of,
           "users": assign.count(), "als_users": uidx.count()}
    (spark.createDataFrame([(json.dumps(cfg),)], "value string").coalesce(1)
     .write.mode("overwrite").text(f"{dest}/hybrid_config"))
    assign.unpersist()
    everything.unpersist()
    return cfg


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

    if args.export_only:
        # Reuse the method chosen (and the K-Means / ALS settings used) by an earlier full run.
        path = f"{out}/hybrid_metrics.json"
        if not os.path.exists(path):
            raise SystemExit(f"--export-only: {path} not found; run once without --export-only first")
        prev = json.load(open(path))
        if "serving_method" not in prev:
            raise SystemExit(f"--export-only: {path} predates the export step; rerun without --export-only")
        args.k, args.cluster_list = int(prev["k"]), prev["cluster_list"]
        args.als_rank, args.als_reg = int(prev["als_rank"]), float(prev["als_regParam"])
        cfg = export_serving(reviews, items, args, prev["serving_method"], args.export)
        t = lap(f"export ({prev['serving_method']}) -> {args.export}", t)
        print(json.dumps(cfg, indent=1), flush=True)
        spark.stop()
        return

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
    # what the app serves: the best of everything tried, judged on validation only (never on test)
    serving = sweep.sort_values(["ndcg@10", "method"], ascending=[False, True]).iloc[0].method
    info.update(best_fallback=best_fb, best_blend=best_bl, serving_method=serving)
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

    if args.export:
        tdf.unpersist()
        train.unpersist()
        info["export"] = export_serving(reviews, items, args, serving, args.export)
        t = lap(f"export ({serving}) -> {args.export}", t)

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
