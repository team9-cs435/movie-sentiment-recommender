#!/usr/bin/env python3
"""ALS collaborative-filtering recommender (CS435 final project, team9).

Companion to kmeans_recommender.py. It uses the SAME time split (train < cutoff <= test),
the SAME evaluation users (warm users with >= 1 new positive test item) and the SAME ranking
metric code, so its numbers go straight into one table next to the global and K-Means methods.

Two ALS models, because the two questions need different objectives:
  * implicit ALS   - trained on positive reviews (rating >= 4) as "this user liked this item".
                     Used for top-K ranking (Precision/Recall/NDCG/Hit @K, coverage).
  * explicit ALS   - trained on the star ratings. Used for rating prediction (RMSE / MAE).
                     "Baseline + latent factors" (Koren, Bell & Volinsky 2009): ALS is fit to the
                     residual rating - (global mean + user bias + item bias), because Spark's ALS has
                     no bias terms and on raw ratings sparse users collapse towards 0 stars. The
                     same setup tune_ml_model.py found best (regParam 1.0).

Hyper-parameters (rank, regParam) for the ranking model are chosen on a VALIDATION period
(the last --val-days days before the cutoff), never on the test period. The chosen model is then
refit on all training data and scored on the test period exactly once.

Outputs (in --out):
  als_sweep.csv        validation NDCG@10 etc. for every (rank, regParam) tried
  ranking_metrics.csv  same columns as the K-Means file (method = als_implicit), per user segment
  rating_metrics.csv   RMSE / MAE of explicit ALS, plus the global-mean and user+item-bias
                       baselines on the same rows
  als_metrics.json     run info and timings
"""
import argparse
import json
import os
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Same metric implementation as the K-Means script => directly comparable numbers.
from kmeans_recommender import ranking_metrics


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="hdfs:///user/wilvalen/final_project/clean")
    p.add_argument("--out", default="results/als", help="local dir for CSV/JSON results")
    p.add_argument("--quick", action="store_true", help="use <data>_quick (1%% sample), write <out>_quick")
    p.add_argument("--local", action="store_true", help="run with master local[*]")
    p.add_argument("--cutoff", default="2020-01-01", help="train < cutoff <= test (keep equal to K-Means)")
    p.add_argument("--val-days", type=int, default=365, help="validation window = last N days before cutoff")
    p.add_argument("--ranks", default="16,32,64", help="ALS ranks to try on validation")
    p.add_argument("--regs", default="0.1", help="ALS regParam values to try on validation")
    p.add_argument("--alpha", type=float, default=20.0, help="implicit-feedback confidence scale")
    p.add_argument("--max-iter", type=int, default=10)
    p.add_argument("--rating-rank", type=int, default=32, help="rank of the explicit (rating) ALS")
    p.add_argument("--rating-reg", type=float, default=1.0,
                   help="regParam of the explicit ALS (1.0 = best in tune_ml_model.py)")
    p.add_argument("--bias-reg", type=float, default=10.0,
                   help="shrinkage of the user/item biases towards 0 (in pseudo-ratings)")
    p.add_argument("--topk", default="5,10,20", help="K values for the ranking metrics")
    p.add_argument("--candidates", type=int, default=150,
                   help="items requested per user before removing already-seen ones (must exceed max topk)")
    p.add_argument("--eval-users", type=int, default=0, help="evaluate on a random sample of N users (0 = all)")
    p.add_argument("--val-users", type=int, default=50000,
                   help="validation users sampled for model selection (0 = all); smaller = much faster")
    p.add_argument("--min-train-reviews", type=int, default=1,
                   help="drop users with fewer training reviews from ALS training")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ----------------------------------------------------------------------------- helpers

def segment_col():
    """Same activity buckets as kmeans_recommender (by number of training reviews)."""
    n = F.col("n_train")
    return (F.when(n == 1, "1 review").when(n < 5, "2-4 reviews")
             .when(n < 20, "5-19 reviews").otherwise("20+ reviews"))


def make_eval_users(fit, holdout, n_users, seed):
    """Warm users with >= 1 NEW positive item in the holdout period (identical rule to K-Means)."""
    seen = fit.groupBy("reviewer_id").agg(F.collect_set("movie_id").alias("seen"),
                                          F.count("*").alias("n_train"))
    rel = (holdout.filter("pos = 1")
           .join(fit.select("reviewer_id", "movie_id"), ["reviewer_id", "movie_id"], "left_anti")
           .groupBy("reviewer_id").agg(F.collect_set("movie_id").alias("rel")))
    users = (seen.join(rel, "reviewer_id").withColumn("segment", segment_col()).drop("n_train"))
    if n_users:
        n_all = users.count()
        users = users.sample(fraction=min(1.0, n_users / max(n_all, 1)), seed=seed)
    return users.persist(StorageLevel.MEMORY_AND_DISK)


def build_index(df, col, name):
    """Distributed string -> dense int index. Sorted first so the mapping is deterministic;
    nothing is collected to the driver (StringIndexer would collect every label)."""
    spark = df.sparkSession
    rdd = df.select(col).distinct().sort(col).rdd.zipWithIndex().map(lambda x: (x[0][0], int(x[1])))
    return spark.createDataFrame(rdd, [col, name]).persist(StorageLevel.MEMORY_AND_DISK)


def bias_terms(train, global_mean, reg):
    """Shrunk item and user biases (the 'baseline predictor'): item bias first, then the user bias
    on what the item bias leaves. Dividing by (n + reg) pulls biases with few ratings towards 0."""
    mu = F.lit(global_mean)
    b_item = (train.groupBy("movie_id")
              .agg((F.sum(F.col("rating") - mu) / (F.count("*") + F.lit(reg))).alias("b_item"))
              .persist(StorageLevel.MEMORY_AND_DISK))
    b_user = (train.join(b_item, "movie_id").groupBy("reviewer_id")
              .agg((F.sum(F.col("rating") - mu - F.col("b_item")) / (F.count("*") + F.lit(reg))).alias("b_user"))
              .persist(StorageLevel.MEMORY_AND_DISK))
    return b_item, b_user


def fit_implicit(fit, rank, reg, alpha, max_iter, seed, min_reviews):
    """Implicit ALS on positive reviews. Returns (model, user_index, item_index)."""
    pos = fit.filter("pos = 1")
    if min_reviews > 1:
        keep = fit.groupBy("reviewer_id").count().filter(F.col("count") >= min_reviews).select("reviewer_id")
        pos = pos.join(keep, "reviewer_id")
    uidx, iidx = build_index(pos, "reviewer_id", "user_idx"), build_index(pos, "movie_id", "item_idx")
    data = (pos.join(uidx, "reviewer_id").join(iidx, "movie_id")
            .select("user_idx", "item_idx", F.lit(1.0).alias("pref")))
    als = ALS(rank=rank, regParam=reg, alpha=alpha, maxIter=max_iter, implicitPrefs=True,
              userCol="user_idx", itemCol="item_idx", ratingCol="pref", seed=seed,
              coldStartStrategy="drop", nonnegative=False)
    return als.fit(data), uidx, iidx


def recommend(model, uidx, iidx, eval_users, n_cand, kmax):
    """Top-n_cand items per eval user from ALS, mapped back to movie_id, seen items removed."""
    u = eval_users.join(uidx, "reviewer_id").select("reviewer_id", "user_idx")
    recs = model.recommendForUserSubset(u.select("user_idx"), n_cand)
    ex = (recs.select("user_idx", F.posexplode("recommendations").alias("pos", "r"))
          .select("user_idx", "pos", F.col("r.item_idx").alias("item_idx"))
          .join(F.broadcast(iidx), "item_idx"))
    ordered = (ex.groupBy("user_idx")
               .agg(F.sort_array(F.collect_list(F.struct("pos", "movie_id"))).alias("s"))
               .select("user_idx", F.expr("transform(s, x -> x.movie_id)").alias("cands")))
    out = (eval_users.join(u, "reviewer_id", "left").join(ordered, "user_idx", "left")
           .withColumn("recs", F.slice(F.array_except(F.coalesce("cands", F.array().cast("array<string>")),
                                                      F.col("seen")), 1, kmax)))
    return out


def score(users_with_recs, method, ks):
    """Per-segment + overall metrics and catalogue coverage (same layout as kmeans evaluate())."""
    per_user = users_with_recs.select("segment", *ranking_metrics("recs", ks))
    mcols = [c for c in per_user.columns if c != "segment"]
    seg = (per_user.groupBy("segment")
           .agg(F.count("*").alias("users"), *[F.sum(c).alias(c) for c in mcols]).toPandas())
    res = pd.concat([seg, seg[["users"] + mcols].sum().to_frame().T.assign(segment="all")])
    res[mcols] = res[mcols].div(res["users"], axis=0)
    res.insert(0, "method", method)
    pos = users_with_recs.select(F.posexplode("recs").alias("pos", "movie_id"))
    cov = pos.agg(*[F.countDistinct(F.when(F.col("pos") < k, F.col("movie_id"))).alias(f"coverage_items@{k}")
                    for k in ks]).first().asDict()
    return res, cov


# ----------------------------------------------------------------------------- main

def main():
    args = parse_args()
    data = args.data.rstrip("/") + ("_quick" if args.quick and not args.data.endswith("_quick") else "")
    out = args.out + ("_quick" if args.quick and not args.out.endswith("_quick") else "")
    os.makedirs(out, exist_ok=True)
    ks = [int(k) for k in args.topk.split(",")]
    kmax = max(ks)
    assert args.candidates > kmax
    ranks = [int(r) for r in args.ranks.split(",")]
    regs = [float(r) for r in args.regs.split(",")]

    builder = SparkSession.builder.appName("CS435 Final - ALS recommender")
    if args.local:
        builder = builder.master("local[*]").config("spark.driver.memory", "4g")
    spark = builder.config("spark.ui.showConsoleProgress", "false").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    t_start, timings, info = time.time(), {}, {"data": data, "cutoff": args.cutoff}

    def lap(name, t):
        timings[name] = round(time.time() - t, 1)
        print(f"[{timings[name]:7.1f}s] {name}", flush=True)
        return time.time()

    # ---- 1. load + time split (identical to kmeans_recommender.load)
    t = time.time()
    cutoff = F.lit(args.cutoff).cast("timestamp")
    reviews = (spark.read.parquet(f"{data}/reviews")
               .select("reviewer_id", "movie_id", "rating", "review_ts")
               .withColumn("is_train", F.col("review_ts") < cutoff)
               .withColumn("pos", (F.col("rating") >= 4).cast("int")))
    train = reviews.filter("is_train").persist(StorageLevel.MEMORY_AND_DISK)
    test = reviews.filter(~F.col("is_train"))
    val_start = (pd.Timestamp(args.cutoff) - pd.Timedelta(days=args.val_days)).strftime("%Y-%m-%d")
    fit_tr = train.filter(F.col("review_ts") < F.lit(val_start).cast("timestamp"))     # model-selection fit
    val = train.filter(F.col("review_ts") >= F.lit(val_start).cast("timestamp"))       # model-selection holdout
    g = train.agg(F.count("*").alias("n"), F.avg("rating").alias("mean")).first()
    global_mean = g["mean"]
    info.update(train_reviews=g["n"], train_mean_rating=global_mean, validation_start=val_start)
    t = lap("load + split", t)

    # ---- 2. choose rank / regParam on the validation period
    val_users = make_eval_users(fit_tr, val, args.val_users, args.seed)
    info["val_users"] = val_users.count()
    sweep = []
    for rank in ranks:
        for reg in regs:
            tk = time.time()
            model, uidx, iidx = fit_implicit(fit_tr, rank, reg, args.alpha, args.max_iter, args.seed,
                                             args.min_train_reviews)
            res, cov = score(recommend(model, uidx, iidx, val_users, args.candidates, kmax), "als_implicit", ks)
            row = res[res.segment == "all"].iloc[0]
            sweep.append({"rank": rank, "regParam": reg, "alpha": args.alpha,
                          **{c: row[c] for c in ["precision@10", "recall@10", "ndcg@10", "hit@10"]},
                          "coverage_items@10": cov["coverage_items@10"] if 10 in ks else None,
                          "seconds": round(time.time() - tk, 1)})
            print(f"   rank={rank:<3} reg={reg:<5} val NDCG@10={row['ndcg@10']:.4f} "
                  f"P@10={row['precision@10']:.4f} ({sweep[-1]['seconds']}s)", flush=True)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(f"{out}/als_sweep.csv", index=False)
    best = sweep.sort_values("ndcg@10", ascending=False).iloc[0]
    info["best_rank"], info["best_regParam"] = int(best["rank"]), float(best["regParam"])
    val_users.unpersist()
    t = lap("validation sweep", t)

    # ---- 3. refit on ALL training data with the chosen setting, score on test ONCE
    model, uidx, iidx = fit_implicit(train, info["best_rank"], info["best_regParam"], args.alpha,
                                     args.max_iter, args.seed, args.min_train_reviews)
    eval_users = make_eval_users(train, test, args.eval_users, args.seed)
    info["eval_users"] = eval_users.count()
    res, cov = score(recommend(model, uidx, iidx, eval_users, args.candidates, kmax), "als_implicit", ks)
    metrics = res.assign(k=0).merge(pd.DataFrame([{**cov, "method": "als_implicit"}]), on="method", how="left")
    metrics.to_csv(f"{out}/ranking_metrics.csv", index=False)
    t = lap("final implicit ALS + test ranking", t)

    # ---- 4. explicit ALS for rating prediction on ALL test ratings
    # Baseline + latent factors: ALS only learns what global mean + user bias + item bias miss.
    b_item, b_user = bias_terms(train, global_mean, args.bias_reg)
    uidx_e = build_index(train, "reviewer_id", "user_idx")
    iidx_e = build_index(train, "movie_id", "item_idx")
    tr_e = (train.join(b_item, "movie_id").join(b_user, "reviewer_id")
            .join(uidx_e, "reviewer_id").join(iidx_e, "movie_id")
            .select("user_idx", "item_idx",
                    (F.col("rating") - F.lit(global_mean) - F.col("b_user") - F.col("b_item"))
                    .cast("float").alias("rating")))
    als_e = ALS(rank=args.rating_rank, regParam=args.rating_reg, maxIter=args.max_iter,
                userCol="user_idx", itemCol="item_idx", ratingCol="rating", seed=args.seed,
                coldStartStrategy="nan")
    model_e = als_e.fit(tr_e)
    # Persisted so the row ids stay fixed: monotonically_increasing_id can change on recomputation.
    tp = (test.select("reviewer_id", "movie_id", "rating")
          .withColumn("row_id", F.monotonically_increasing_id())      # test can repeat (user, item) pairs
          .join(uidx_e, "reviewer_id", "left").join(iidx_e, "movie_id", "left")
          .join(b_user, "reviewer_id", "left").join(b_item, "movie_id", "left")
          .withColumn("base", F.lit(global_mean) + F.coalesce("b_user", F.lit(0.0)) + F.coalesce("b_item", F.lit(0.0)))
          .persist(StorageLevel.MEMORY_AND_DISK))
    pred = model_e.transform(tp.filter(F.col("user_idx").isNotNull() & F.col("item_idx").isNotNull()))
    clip = lambda c: F.greatest(F.lit(1.0), F.least(F.lit(5.0), c))                    # noqa: E731
    scored = (tp.join(pred.select("row_id", "prediction"), "row_id", "left")
              .withColumn("known", F.col("prediction").isNotNull() & ~F.isnan("prediction"))
              # unknown user or item (cold start): no factor term, just the baseline
              .withColumn("p_als", clip(F.col("base") + F.when(F.col("known"), F.col("prediction")).otherwise(0.0)))
              .withColumn("p_bias", clip(F.col("base")))
              .withColumn("p_global", F.lit(global_mean)))

    def errors(df):
        return df.agg(F.count("*").alias("n"),
                      *[e for p in ("p_global", "p_bias", "p_als")
                        for e in (F.sqrt(F.avg((F.col(p) - F.col("rating")) ** 2)).alias(f"{p}_rmse"),
                                  F.avg(F.abs(F.col(p) - F.col("rating"))).alias(f"{p}_mae"))]).first()

    allr, known = errors(scored), errors(scored.filter("known"))
    names = {"p_global": "global_mean", "p_bias": "user_item_bias", "p_als": "als_explicit"}
    rating = pd.DataFrame(
        [{"predictor": names[p], "rmse": r[f"{p}_rmse"], "mae": r[f"{p}_mae"], "rows": rows}
         for rows, r in (("all test", allr), ("known user+item", known)) for p in names])
    tp.unpersist()
    rating.to_csv(f"{out}/rating_metrics.csv", index=False)
    info.update(test_ratings=allr["n"], test_ratings_known_user_item=known["n"])
    t = lap("explicit ALS + rating metrics", t)

    timings["total"] = round(time.time() - t_start, 1)
    info["seconds"] = timings
    with open(f"{out}/als_metrics.json", "w") as f:
        json.dump(info, f, indent=2, default=float)

    print("\n" + json.dumps({k: v for k, v in info.items() if k != "seconds"}, indent=1, default=float))
    print("\nValidation sweep:\n" + sweep.to_string(index=False))
    print("\nTest ranking metrics (best config):")
    print(metrics[["method", "segment", "users", "precision@10", "recall@10", "ndcg@10", "hit@10",
                   "coverage_items@10"]].to_string(index=False))
    print("\nRating prediction:\n" + rating.to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
