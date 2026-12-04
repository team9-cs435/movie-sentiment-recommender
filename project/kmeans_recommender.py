"""K-Means++ user segmentation + cluster-based recommendations, evaluated against baselines.

Reads the cleaned Parquet from preprocess.py and writes CSV/JSON results (no plots;
see plot_kmeans.py).

Pipeline
  1. Time-based split. Train = reviews before --cutoff, test = reviews on/after it.
     Everything the models learn comes from train only; test is the "future" we try
     to predict. (A random split would leak future popularity into training.)
  2. User feature vectors (~30 features, from train): rating habits, harshness vs.
     other reviewers of the same items, activity, taste for popular/acclaimed items,
     genre mix and format mix. Standardised to mean 0 / sd 1 so no feature dominates
     the Euclidean distance just because of its units.
  3. K-Means (Spark MLlib, k-means|| initialisation = the scalable parallel version of
     K-Means++) for every k in --k-values, fit on users with >= --min-train-reviews
     reviews (1-review users have very noisy profiles), then every user is assigned
     to the nearest centroid. Cluster quality: WSSSE (within-cluster sum of squared
     errors; always falls as k grows, look for the "elbow") and Silhouette (-1..1,
     higher = tighter, better-separated clusters).
  4. Recommenders. Three ways to score items, each run globally (one list for
     everyone: the baseline) and per cluster (the K-Means recommender):
        top_rated       Bayesian-average rating (proposal: "top-rated items in the cluster")
        popular         number of positive (4-5 star) ratings
        popular_recent  positive ratings in the last year of train ("trending")
     The global vs. cluster pair for each scoring rule differs ONLY in the
     clustering, so the comparison isolates what the clusters add.
     Items the user already reviewed in train are never recommended.
  5. Ranking evaluation on "warm" test users (they have train history and at least
     one 4-5 star test review of an item they had not reviewed before):
     Precision@K, Recall@K, NDCG@K, HitRate@K and catalogue coverage, overall and by
     user-activity segment.
  6. Rating prediction (the proposal's global/user-average baselines): RMSE and MAE
     on all test ratings for global mean, user mean, item mean, user+item bias, and
     the cluster's average for the item.

Usage (cluster):  ./run_kmeans.sh [--quick]
Usage (local):    python kmeans_recommender.py --data file:///path/clean_quick --out results/kmeans_quick --local
"""
import argparse
import json
import os
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

# Genre buckets: regexes over the item's lower-cased `categories` + `genre` text.
# An item can be in several buckets (e.g. "Action & Adventure" + "Science Fiction").
GENRES = {
    "drama": r"drama",
    "comedy": r"comedy",
    "action": r"action|adventure|\bwar\b|western",
    "scifi_fantasy": r"science fiction|sci-fi|fantasy",
    "horror": r"horror",
    "thriller": r"mystery|thriller|suspense",
    "kids_family": r"kids|family|animation",
    "anime": r"anime",
    "documentary": r"documentary",
    "romance": r"romance",
    "music_arts": r"music|musical|performing arts|concert",
    "fitness_special": r"fitness|exercise|yoga|special interest|religio|faith",
    "tv": r"\btv\b|television",
    "sports": r"sport",
}
RECOMMENDERS = ["top_rated", "popular", "popular_recent"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="hdfs:///user/wilvalen/final_project/clean")
    p.add_argument("--out", default="results/kmeans", help="local dir for CSV/JSON results")
    p.add_argument("--quick", action="store_true", help="use <data>_quick (1%% sample), write <out>_quick")
    p.add_argument("--local", action="store_true", help="run with master local[*]")
    p.add_argument("--cutoff", default="2020-01-01", help="train < cutoff <= test")
    p.add_argument("--k-values", default="4,8,16,32,64", help="k values to sweep")
    p.add_argument("--min-train-reviews", type=int, default=3, help="min train reviews to be used in the K-Means fit")
    p.add_argument("--topk", default="5,10,20", help="K values for the ranking metrics")
    p.add_argument("--candidates", type=int, default=150,
                   help="items kept per list before removing already-seen ones (must exceed max K)")
    p.add_argument("--prior", type=float, default=20.0,
                   help="Bayesian-average prior weight: an item needs ~this many ratings to escape the global mean")
    p.add_argument("--silhouette-sample", type=int, default=200_000, help="users sampled to compute Silhouette")
    p.add_argument("--eval-users", type=int, default=0, help="evaluate on a random sample of N users (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ----------------------------------------------------------------------------- data

def load(spark, data, cutoff):
    """Reviews (with a train/test flag) and item metadata features."""
    r = (spark.read.parquet(f"{data}/reviews")
         .select("reviewer_id", "movie_id", "rating", "review_ts", "verified_purchase",
                 "helpful_vote", "has_text")
         .withColumn("is_train", F.col("review_ts") < F.lit(cutoff).cast("timestamp"))
         .withColumn("pos", (F.col("rating") >= 4).cast("int")))

    it = spark.read.parquet(f"{data}/items").select("movie_id", "main_category", "categories", "genre")
    text = F.lower(F.concat_ws("|", F.coalesce("categories", F.array().cast("array<string>")),
                               F.coalesce("genre", F.lit(""))))
    for g, rx in GENRES.items():
        it = it.withColumn(f"g_{g}", text.rlike(rx).cast("double"))
    it = (it.withColumn("g_none", (sum(F.col(f"g_{g}") for g in GENRES) == 0).cast("double"))
            .withColumn("f_prime", (F.col("main_category") == "Prime Video").cast("double"))
            .withColumn("f_bluray", F.array_contains("categories", "Blu-ray").cast("double"))
            .withColumn("f_dvd", F.array_contains("categories", "DVD").cast("double"))
            .drop("main_category", "categories", "genre"))
    return r, it


def user_features(train, items, cutoff):
    """One row per train user with interpretable features (raw units) + activity segment."""
    item_stats = train.groupBy("movie_id").agg(F.count("*").alias("item_n"), F.avg("rating").alias("item_mean"))
    t = (train.join(item_stats, "movie_id")
         .join(items, "movie_id", "left")
         .withColumn("dev", F.col("rating") - F.col("item_mean")))
    gcols = [f"g_{g}" for g in GENRES] + ["g_none", "f_prime", "f_bluray", "f_dvd"]
    days = lambda c: F.unix_timestamp(c) / 86400.0                       # noqa: E731
    u = t.groupBy("reviewer_id").agg(
        F.count("*").alias("n_train"),
        F.avg("rating").alias("mean_rating"),
        F.coalesce(F.stddev("rating"), F.lit(0.0)).alias("sd_rating"),
        F.avg((F.col("rating") == 5).cast("double")).alias("share_5star"),
        F.avg((F.col("rating") <= 2).cast("double")).alias("share_low"),
        # harshness: how far the user's ratings sit from everyone else's for the same items
        F.avg("dev").alias("mean_dev_from_item"),
        F.avg(F.col("verified_purchase").cast("double")).alias("share_verified"),
        F.avg(F.col("has_text").cast("double")).alias("share_with_text"),
        F.avg(F.log1p("helpful_vote")).alias("mean_log_helpful"),
        F.avg(F.log1p("item_n")).alias("mean_log_item_pop"),      # mainstream vs. niche taste
        F.avg("item_mean").alias("mean_item_rating"),             # taste for acclaimed titles
        ((F.max(days("review_ts")) - F.min(days("review_ts"))) / 365.25).alias("active_years"),
        ((days(F.lit(cutoff).cast("timestamp")) - F.max(days("review_ts"))) / 365.25).alias("years_since_last"),
        *[F.avg(F.coalesce(F.col(c), F.lit(0.0))).alias(c) for c in gcols])
    u = (u.withColumn("log_n_train", F.log1p("n_train"))
          .withColumn("segment", F.when(F.col("n_train") == 1, "1 review")
                      .when(F.col("n_train") <= 4, "2-4 reviews")
                      .when(F.col("n_train") <= 19, "5-19 reviews")
                      .otherwise("20+ reviews")))
    feats = ["log_n_train", "mean_rating", "sd_rating", "share_5star", "share_low", "mean_dev_from_item",
             "share_verified", "share_with_text", "mean_log_helpful", "mean_log_item_pop", "mean_item_rating",
             "active_years", "years_since_last"] + gcols
    return u, feats


# -------------------------------------------------------------------- recommenders

def candidate_lists(train_g, group_col, n_cand, prior, global_mean, recent_from):
    """Top-n_cand items per group for each scoring rule -> {name: DataFrame(group, cands array)}.

    train_g has one row per train review with a `group_col` column (the user's cluster,
    or a constant for the global baselines).
    """
    # One pass over train: per (group, item) counts. Cached because all three scoring
    # rules below read it.
    s = train_g.groupBy(group_col, "movie_id").agg(
        F.count("*").alias("n"), F.sum("rating").alias("sum_r"), F.sum("pos").alias("n_pos"),
        F.sum(F.when(F.col("review_ts") >= F.lit(recent_from).cast("timestamp"), F.col("pos"))
              .otherwise(0)).alias("n_pos_recent")).persist(StorageLevel.MEMORY_AND_DISK)
    scores = {
        # Bayesian average: (sum of ratings + prior * global mean) / (n + prior). An item
        # with 2 five-star ratings doesn't beat one with 2,000 ratings averaging 4.8.
        "top_rated": (F.col("sum_r") + F.lit(prior * global_mean)) / (F.col("n") + F.lit(prior)),
        "popular": F.col("n_pos").cast("double"),
        "popular_recent": F.col("n_pos_recent").cast("double"),
    }
    out = {}
    for name, score in scores.items():
        w = Window.partitionBy(group_col).orderBy(F.desc("score"), F.desc("n"), "movie_id")
        out[name] = (s.withColumn("score", score)
                     .filter(F.col("score") > 0)
                     .withColumn("rk", F.row_number().over(w))
                     .filter(F.col("rk") <= n_cand)
                     .groupBy(group_col)
                     # sort by rank, then keep just the ids -> ordered candidate list
                     .agg(F.sort_array(F.collect_list(F.struct("rk", "movie_id"))).alias("c"))
                     .select(group_col, F.col("c.movie_id").alias("cands"))
                     .persist(StorageLevel.MEMORY_AND_DISK))
        out[name].count()          # materialise now (tiny: groups x n_cand ids) ...
    s.unpersist()                  # ... so the big per-item table can be dropped
    return out


def ranking_metrics(rec_col, ks):
    """Per-user Precision/Recall/NDCG/Hit @K, using Spark higher-order array functions.

    Expects one row per evaluated user with `rel` (array of relevant test items) and
    rec_col (ordered array of recommended items, already excluding seen items).
    """
    cols = []
    for k in ks:
        rec_k = F.slice(F.col(rec_col), 1, k)
        hits = F.size(F.array_intersect(rec_k, F.col("rel")))
        # DCG = sum over rank positions i (1-based) of 1/log2(i+1) if the item is relevant
        # Guard the empty list: sequence(1, 0) counts DOWN to [1, 0] in Spark, it isn't empty.
        dcg = F.expr(f"IF(size({rec_col}) = 0, 0D, aggregate(sequence(1, least({k}, size({rec_col}))), 0D, "
                     f"(acc, i) -> acc + IF(array_contains(rel, {rec_col}[i-1]), 1D / log2(i + 1), 0D)))")
        idcg = F.expr(f"aggregate(sequence(1, least({k}, size(rel))), 0D, (acc, i) -> acc + 1D / log2(i + 1))")
        cols += [(hits / F.lit(k)).alias(f"precision@{k}"),
                 (hits / F.size("rel")).alias(f"recall@{k}"),
                 (dcg / idcg).alias(f"ndcg@{k}"),
                 (hits > 0).cast("double").alias(f"hit@{k}")]
    return cols


def evaluate(eval_users, lists, group_col, method_prefix, ks, kmax):
    """Attach each recommender's list to every eval user and average the metrics."""
    rows, cover = [], []
    for name, cands in lists.items():
        method = f"{method_prefix}_{name}"
        u = (eval_users.join(F.broadcast(cands), group_col, "left")
             .withColumn("recs", F.slice(F.array_except(F.coalesce("cands", F.array().cast("array<string>")),
                                                        F.col("seen")), 1, kmax)))
        per_user = u.select("segment", *ranking_metrics("recs", ks))
        mcols = [c for c in per_user.columns if c != "segment"]
        # one Spark job: per-segment sums; the overall row is derived from them on the driver
        seg = (per_user.groupBy("segment")
               .agg(F.count("*").alias("users"), *[F.sum(c).alias(c) for c in mcols]).toPandas())
        res = pd.concat([seg, seg[["users"] + mcols].sum().to_frame().T.assign(segment="all")])
        res[mcols] = res[mcols].div(res["users"], axis=0)        # sums -> means
        res.insert(0, "method", method)
        rows.append(res)
        # catalogue coverage: how many distinct items does this method ever recommend?
        # (global lists recommend ~the same K items to everyone; clusters should diversify)
        pos = u.select(F.posexplode(F.col("recs")).alias("pos", "movie_id"))
        cov = pos.agg(*[F.countDistinct(F.when(F.col("pos") < k, F.col("movie_id"))).alias(f"coverage_items@{k}")
                        for k in ks]).first().asDict()
        cov["method"] = method
        cover.append(cov)
    for cands in lists.values():
        cands.unpersist()
    return pd.concat(rows), pd.DataFrame(cover)


# ----------------------------------------------------------------------------- main

def main():
    args = parse_args()
    data = args.data.rstrip("/") + ("_quick" if args.quick and not args.data.endswith("_quick") else "")
    out = args.out + ("_quick" if args.quick and not args.out.endswith("_quick") else "")
    os.makedirs(out, exist_ok=True)
    ks = [int(k) for k in args.topk.split(",")]
    kmax = max(ks)
    k_values = [int(k) for k in args.k_values.split(",")]
    assert args.candidates > kmax

    builder = SparkSession.builder.appName("CS435 Final - kmeans recommender")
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

    t = time.time()
    reviews, items = load(spark, data, args.cutoff)
    train = reviews.filter("is_train").persist(StorageLevel.MEMORY_AND_DISK)
    test = reviews.filter(~F.col("is_train"))
    g = train.agg(F.count("*").alias("n"), F.avg("rating").alias("mean"), F.max("review_ts").alias("last")).first()
    global_mean = g["mean"]
    recent_from = (pd.Timestamp(args.cutoff) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    info.update(train_reviews=g["n"], train_mean_rating=global_mean, recent_window_start=recent_from)
    t = lap("load + split", t)

    # ---- 2. user features
    users, feats = user_features(train, items, args.cutoff)
    assembler = VectorAssembler(inputCols=feats, outputCol="raw_features")
    users = assembler.transform(users)
    fit_users = users.filter(F.col("n_train") >= args.min_train_reviews)
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True).fit(fit_users)
    users = scaler.transform(users).drop("raw_features").persist(StorageLevel.MEMORY_AND_DISK)
    fit_set = users.filter(F.col("n_train") >= args.min_train_reviews).select("features") \
                   .persist(StorageLevel.MEMORY_AND_DISK)
    info["train_users"] = users.count()
    info["kmeans_fit_users"] = fit_set.count()
    t = lap("user features", t)

    # ---- 5a. evaluation users: warm users with >= 1 new positive test item
    seen = train.groupBy("reviewer_id").agg(F.collect_set("movie_id").alias("seen"))
    rel = (test.filter("pos = 1").join(train.select("reviewer_id", "movie_id"), ["reviewer_id", "movie_id"], "left_anti")
           .groupBy("reviewer_id").agg(F.collect_set("movie_id").alias("rel")))
    eval_users = users.select("reviewer_id", "segment").join(rel, "reviewer_id").join(seen, "reviewer_id")
    if args.eval_users:
        n_all = eval_users.count()
        eval_users = eval_users.sample(fraction=min(1.0, args.eval_users / max(n_all, 1)), seed=args.seed)
    eval_users = eval_users.persist(StorageLevel.MEMORY_AND_DISK)
    catalog = train.select("movie_id").distinct()
    reach = (eval_users.select(F.explode("rel").alias("movie_id")).groupBy("movie_id").count()
             .join(catalog.withColumn("in_train", F.lit(1)), "movie_id", "left")
             .agg(F.sum("count").alias("rel_total"),
                  F.sum(F.when(F.col("in_train") == 1, F.col("count"))).alias("rel_in_train"))).first()
    info.update(eval_users=eval_users.count(), train_catalog_items=catalog.count(),
                relevant_test_items=reach["rel_total"],
                # items first released after the cutoff can't be recommended by ANY method here
                share_relevant_items_seen_in_train=(reach["rel_in_train"] or 0) / max(reach["rel_total"] or 1, 1),
                test_users_total=test.select("reviewer_id").distinct().count())
    t = lap("evaluation set", t)

    # ---- 4/5. global baselines (one list for everyone: the group column is a constant)
    train_global = train.withColumn("grp", F.lit(0))
    glob_lists = candidate_lists(train_global, "grp", args.candidates, args.prior, global_mean, recent_from)
    glob_metrics, glob_cov = evaluate(eval_users.withColumn("grp", F.lit(0)), glob_lists, "grp", "global", ks, kmax)
    all_metrics, all_cov = [glob_metrics.assign(k=0)], [glob_cov.assign(k=0)]
    t = lap("global baselines", t)

    # ---- 3/4/5. K-Means sweep: fit, score, recommend, evaluate for every k
    sweep = []
    sil_frac = min(1.0, args.silhouette_sample / max(info["kmeans_fit_users"], 1))
    sil_sample = fit_set.sample(fraction=sil_frac, seed=args.seed).persist(StorageLevel.MEMORY_AND_DISK)
    evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster", metricName="silhouette")
    models = {}
    for k in k_values:
        tk = time.time()
        km = KMeans(k=k, featuresCol="features", predictionCol="cluster", initMode="k-means||",
                    maxIter=40, seed=args.seed)
        model = km.fit(fit_set)
        fit_s = time.time() - tk
        sil = evaluator.evaluate(model.transform(sil_sample))
        models[k] = model
        row = {"k": k, "wssse": model.summary.trainingCost, "silhouette": sil,
               "iterations": model.summary.numIter, "fit_seconds": round(fit_s, 1),
               "min_cluster_size": min(model.summary.clusterSizes),
               "max_cluster_size": max(model.summary.clusterSizes)}

        # assign EVERY train user (incl. 1-2 review users) to their nearest centroid
        assign = model.transform(users.select("reviewer_id", "features")).select("reviewer_id", "cluster")
        train_c = train.join(assign, "reviewer_id")
        lists = candidate_lists(train_c, "cluster", args.candidates, args.prior, global_mean, recent_from)
        m, cov = evaluate(eval_users.join(assign, "reviewer_id"), lists, "cluster", "cluster", ks, kmax)
        all_metrics.append(m.assign(k=k))
        all_cov.append(cov.assign(k=k))
        row["seconds_total"] = round(time.time() - tk, 1)
        sweep.append(row)
        p10 = m[(m.segment == "all") & (m.method == "cluster_popular_recent")]["precision@10"].iloc[0]
        print(f"   k={k:<3} WSSSE={row['wssse']:.4g} silhouette={sil:.3f} iters={row['iterations']} "
              f"P@10(cluster_popular_recent)={p10:.4f} ({row['seconds_total']}s)", flush=True)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(f"{out}/k_sweep.csv", index=False)
    metrics = pd.concat(all_metrics).merge(pd.concat(all_cov), on=["method", "k"], how="left")
    metrics.to_csv(f"{out}/ranking_metrics.csv", index=False)
    t = lap("k-means sweep + cluster recommenders", t)

    # ---- cluster profiles for the k with the best silhouette (interpretable personas)
    best_k = int(sweep.sort_values("silhouette", ascending=False).iloc[0]["k"])
    info["best_k_by_silhouette"] = best_k
    assign = models[best_k].transform(users.select("reviewer_id", "features")).select("reviewer_id", "cluster")
    prof = (users.join(assign, "reviewer_id").groupBy("cluster")
            .agg(F.count("*").alias("users"), F.sum("n_train").alias("reviews"),
                 *[F.avg(c).alias(c) for c in ["n_train"] + feats])
            .orderBy("cluster").toPandas())
    prof.to_csv(f"{out}/cluster_profiles_k{best_k}.csv", index=False)
    t = lap("cluster profiles", t)

    # ---- 6. rating prediction baselines (RMSE / MAE) on ALL test ratings
    lam = 10.0      # shrinkage: users/items with few ratings are pulled toward the global mean
    i_b = train.groupBy("movie_id").agg((F.sum(F.col("rating") - global_mean) / (F.count("*") + lam)).alias("b_i"))
    u_mean = train.groupBy("reviewer_id").agg(
        ((F.sum("rating") + lam * global_mean) / (F.count("*") + lam)).alias("p_user"))
    u_b = (train.join(i_b, "movie_id").groupBy("reviewer_id")
           .agg((F.sum(F.col("rating") - global_mean - F.col("b_i")) / (F.count("*") + lam)).alias("b_u")))
    assign = models[best_k].transform(users.select("reviewer_id", "features")).select("reviewer_id", "cluster")
    ci = (train.join(assign, "reviewer_id").join(i_b, "movie_id")
          .groupBy("cluster", "movie_id")
          .agg((F.sum(F.col("rating") - global_mean - F.col("b_i")) / (F.count("*") + lam)).alias("b_ci")))
    tp = (test.select("reviewer_id", "movie_id", "rating")
          .join(u_mean, "reviewer_id", "left").join(u_b, "reviewer_id", "left")
          .join(i_b, "movie_id", "left").join(assign, "reviewer_id", "left")
          .join(ci, ["cluster", "movie_id"], "left"))
    clip = lambda c: F.greatest(F.lit(1.0), F.least(F.lit(5.0), c))       # noqa: E731
    bi, bu, bci = (F.coalesce(F.col(c), F.lit(0.0)) for c in ("b_i", "b_u", "b_ci"))
    preds = {
        "global_mean": F.lit(global_mean),
        "user_mean": F.coalesce("p_user", F.lit(global_mean)),
        "item_mean": clip(F.lit(global_mean) + bi),
        "user_item_bias": clip(F.lit(global_mean) + bi + bu),
        f"cluster_item_bias_k{best_k}": clip(F.lit(global_mean) + bi + bu + bci),
    }
    aggs = [F.count("*").alias("test_ratings"),
            F.avg(F.col("p_user").isNotNull().cast("double")).alias("share_known_user"),
            F.avg(F.col("b_i").isNotNull().cast("double")).alias("share_known_item")]
    for name, p in preds.items():
        aggs += [F.sqrt(F.avg((p - F.col("rating")) ** 2)).alias(f"{name}|rmse"),
                 F.avg(F.abs(p - F.col("rating"))).alias(f"{name}|mae")]
    r = tp.agg(*aggs).first().asDict()
    rating = pd.DataFrame([{"predictor": n, "rmse": r[f"{n}|rmse"], "mae": r[f"{n}|mae"]} for n in preds])
    rating.to_csv(f"{out}/rating_metrics.csv", index=False)
    info.update(test_ratings=r["test_ratings"], test_share_known_user=r["share_known_user"],
                test_share_known_item=r["share_known_item"])
    t = lap("rating-prediction baselines", t)

    timings["total"] = round(time.time() - t_start, 1)
    info["seconds"] = timings
    with open(f"{out}/kmeans_metrics.json", "w") as f:
        json.dump(info, f, indent=2, default=float)

    # ---- console summary
    print("\n" + json.dumps({k: v for k, v in info.items() if k != "seconds"}, indent=1, default=float))
    print("\nK sweep:\n" + sweep.to_string(index=False))
    show = metrics[(metrics.segment == "all") & metrics.k.isin([0, best_k])]
    print(f"\nRanking metrics (all eval users; global baselines + clusters at k={best_k}):")
    print(show[["method", "k", "users", "precision@10", "recall@10", "ndcg@10", "hit@10", "coverage_items@10"]]
          .to_string(index=False))
    print("\nRating prediction:\n" + rating.to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
