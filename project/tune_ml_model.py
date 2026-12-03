"""Hyper-parameter tuning for the two models in ml_model.py.

ml_model.py trains its models with hand-picked settings and (for ALS) no held-out data:
  * ALS (explicit ratings):  rank=10 (Spark default), regParam=0.1, maxIter=10, nonnegative=True
  * Sentiment classifier:    Tokenizer -> HashingTF(10,000 features) -> LogisticRegression(maxIter=10, regParam=0)
This script finds better settings in a reproducible way and measures how much they help.

Method (the same for both models)
---------------------------------
1. Split the labelled data into TRAIN / VALIDATION / TEST (random split, fixed seed).
2. Try every setting in a small grid: fit on TRAIN, score on VALIDATION.
3. Pick the best setting on VALIDATION only.
4. Score the chosen setting AND ml_model.py's original setting once on TEST.
   TEST is never used for choosing, so the before/after numbers are honest.
5. Compare against simple baselines (the tuned model should beat them, or it is not worth having).

Data: the cleaned Parquet from preprocess.py (clean/reviews). By default only verified purchases,
like ml_model.py (`--all-reviews` to use everything).

Part 1: ALS rating prediction (`--part als`)
  Metric: RMSE (and MAE) on held-out ratings. Baselines: global mean; user+item bias.
  Grid: target in {raw rating (what ml_model.py does), residual after user+item bias}
        x regParam, then a rank sweep at the best (target, regParam).
  "Residual" means ALS learns rating - (global mean + user bias + item bias). Spark's ALS has no bias
  terms, so on raw ratings its factors waste capacity on "this user rates everything 5". Learning only
  what the biases can't explain is the classic "baseline + latent factors" model (Koren 2009).
  Cold start: users/items not in TRAIN get no ALS prediction (coldStartStrategy="drop"); all metrics
  for ALS and baselines are computed on the SAME rows (those ALS can predict), and we report coverage.

Part 2: sentiment classifier (`--part sentiment`)
  Label: 1 = 4-5 stars, 0 = 1-2 stars (3 stars excluded), as in ml_model.py. ~86% are positive,
  so accuracy alone is misleading (always guessing "positive" gets 86%); we pick on AUC-PR of the
  NEGATIVE class and also report ROC-AUC, accuracy, and per-class F1.
  Grid: features {unigrams, unigrams+bigrams} x {raw counts, TF-IDF}
        x LR regParam x {unweighted, class-balanced weights}.
  The grid is run on a sample of TRAIN (`--tune-rows`, cached in memory) because each LR fit makes
  ~50 passes over the data; the chosen setting and the original one are then refit on ALL of TRAIN.

Outputs (in --out, default results/ml_tuning/):
  als_grid.csv, als_test.csv, sentiment_grid.csv, sentiment_test.csv, tuning_metrics.json
  (json = chosen settings + test-set before/after, ready to paste into ml_model.py / the report)

Usage (cluster):  ./run_tune_ml_model.sh [--quick] [--part als|sentiment|both]
Usage (local):    python tune_ml_model.py --data file:///path/clean_quick --local --quick
"""
import argparse
import json
import os
import time

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.feature import IDF, HashingTF, NGram, RegexTokenizer, SQLTransformer, Tokenizer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="hdfs:///user/wilvalen/final_project/clean")
    p.add_argument("--out", default="results/ml_tuning", help="local dir for CSV/JSON results")
    p.add_argument("--quick", action="store_true", help="use <data>_quick (1%% sample), write <out>_quick")
    p.add_argument("--local", action="store_true", help="run with master local[*]")
    p.add_argument("--part", default="both", choices=["als", "sentiment", "both"])
    p.add_argument("--all-reviews", action="store_true",
                   help="use unverified reviews too (ml_model.py uses verified purchases only)")
    p.add_argument("--seed", type=int, default=42)
    # ALS grid
    p.add_argument("--als-regs", default="0.05,0.1,0.3,1.0", help="regParam values (stage 1, rank 10)")
    p.add_argument("--als-ranks", default="10,25,50", help="ranks to try at the best regParam (stage 2)")
    p.add_argument("--als-max-iter", type=int, default=10)
    p.add_argument("--bias-reg", type=float, default=10.0,
                   help="shrinkage for the user/item bias baseline (acts like that many 'average' ratings)")
    # sentiment grid
    p.add_argument("--tune-rows", type=int, default=400000, help="TRAIN rows used for the sentiment grid")
    p.add_argument("--lr-regs", default="0.001,0.01,0.1")
    p.add_argument("--num-features", type=int, default=1 << 18, help="hash buckets (feature vector width)")
    p.add_argument("--lr-max-iter", type=int, default=50)
    return p.parse_args()


def floats(s):
    return [float(x) for x in s.split(",") if x]


def save_csv(rows, path):
    import csv
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, flush=True)


# =====================================================================================
# Part 1: ALS
# =====================================================================================
def index_ids(df, col, idx_col):
    """String id -> dense int id (ALS needs ints). Same zipWithIndex trick as ml_model.py,
    which avoids StringIndexer's driver-side label array (that ran the driver out of heap)."""
    ids = df.select(col).distinct().rdd.map(lambda r: r[0]).zipWithIndex()
    return ids.toDF([col, idx_col]).withColumn(idx_col, F.col(idx_col).cast("int"))


def fit_biases(train, mu, lam):
    """Regularised user and item biases: b_i first, then b_u on what b_i leaves over.
        b_i = sum(r - mu) / (n_i + lam),   b_u = sum(r - mu - b_i) / (n_u + lam)
    lam shrinks biases of items/users with few ratings towards 0 (i.e. towards the global mean)."""
    b_i = train.groupBy("item").agg((F.sum(F.col("rating") - mu) / (F.count("*") + lam)).alias("b_i"))
    t = train.join(b_i, "item")
    b_u = t.groupBy("user").agg((F.sum(F.col("rating") - mu - F.col("b_i")) / (F.count("*") + lam)).alias("b_u"))
    return b_u, b_i


def add_baseline(df, mu, b_u, b_i):
    """Adds `base` = mu + b_u + b_i (missing bias = 0, i.e. unseen user/item falls back to the mean)."""
    return (df.join(b_i, "item", "left").join(b_u, "user", "left")
              .withColumn("base", F.lit(mu) + F.coalesce("b_u", F.lit(0.0)) + F.coalesce("b_i", F.lit(0.0))))


def err_metrics(df, pred_col):
    """RMSE / MAE of a prediction column (clipped to the 1-5 star range) against `rating`."""
    p = F.least(F.greatest(F.col(pred_col), F.lit(1.0)), F.lit(5.0))
    r = df.agg(F.sqrt(F.avg((p - F.col("rating")) ** 2)).alias("rmse"),
               F.avg(F.abs(p - F.col("rating"))).alias("mae")).first()
    return float(r["rmse"]), float(r["mae"])


def score_als(model, data, target):
    """Predict `data` with an ALS model; returns rows ALS could score with column `pred` (star scale)."""
    pr = model.transform(data)          # coldStartStrategy=drop removes unseen users/items
    if target == "residual":
        pr = pr.withColumn("pred", F.col("base") + F.col("prediction"))
    else:
        pr = pr.withColumn("pred", F.col("prediction"))
    return pr


def run_als(spark, reviews, args, out):
    t0 = time.time()
    seed = args.seed
    r = reviews.select(F.col("reviewer_id"), F.col("movie_id"), F.col("rating").cast("double"))
    u_map = index_ids(r, "reviewer_id", "user")
    i_map = index_ids(r, "movie_id", "item")
    data = (r.join(u_map, "reviewer_id").join(i_map, "movie_id").select("user", "item", "rating")
              .repartition(200, "user").persist(StorageLevel.MEMORY_AND_DISK))
    train, val, test = data.randomSplit([0.8, 0.1, 0.1], seed=seed)
    train = train.persist(StorageLevel.MEMORY_AND_DISK)
    n_train = train.count()
    mu = float(train.agg(F.avg("rating")).first()[0])
    print(f"[als] train {n_train:,} ratings, global mean {mu:.4f}", flush=True)

    b_u, b_i = fit_biases(train, mu, args.bias_reg)
    b_u, b_i = b_u.persist(), b_i.persist()
    train_b = add_baseline(train, mu, b_u, b_i).withColumn("resid", F.col("rating") - F.col("base")) \
        .persist(StorageLevel.MEMORY_AND_DISK)
    val_b = add_baseline(val, mu, b_u, b_i).persist(StorageLevel.MEMORY_AND_DISK)
    test_b = add_baseline(test, mu, b_u, b_i).persist(StorageLevel.MEMORY_AND_DISK)
    train_b.count()
    print(f"[als] val {val_b.count():,}  test {test_b.count():,}", flush=True)

    def fit(target, rank, reg):
        als = ALS(rank=rank, regParam=reg, maxIter=args.als_max_iter, userCol="user", itemCol="item",
                  ratingCol="rating" if target == "raw" else "resid",
                  # raw: same as ml_model.py (ratings are positive, so nonnegative factors are fine)
                  # residual: residuals are +/-, so factors must be allowed to be negative
                  nonnegative=(target == "raw"), coldStartStrategy="drop", seed=seed,
                  intermediateStorageLevel="MEMORY_AND_DISK", finalStorageLevel="MEMORY_AND_DISK")
        return als.fit(train_b)

    def evaluate(model, target, df):
        """ALS + both baselines on exactly the rows ALS can score (users AND items seen in TRAIN)."""
        pr = score_als(model, df, target).persist(StorageLevel.MEMORY_AND_DISK)
        n = pr.count()
        res = {"rows_scored": n}
        res["rmse"], res["mae"] = err_metrics(pr, "pred")
        res["global_mean_rmse"], _ = err_metrics(pr.withColumn("g", F.lit(mu)), "g")
        res["bias_rmse"], res["bias_mae"] = err_metrics(pr, "base")
        pr.unpersist()
        return res

    n_val = val_b.count()
    grid = []

    def trial(target, rank, reg):
        t = time.time()
        model = fit(target, rank, reg)
        res = evaluate(model, target, val_b)
        row = {"target": target, "rank": rank, "regParam": reg, "val_rmse": res["rmse"], "val_mae": res["mae"],
               "val_bias_rmse": res["bias_rmse"], "val_global_rmse": res["global_mean_rmse"],
               "val_coverage": res["rows_scored"] / n_val, "seconds": round(time.time() - t, 1)}
        print(f"[als] {target:8s} rank {rank:3d} reg {reg:<6} val RMSE {res['rmse']:.4f} "
              f"(bias {res['bias_rmse']:.4f})  {row['seconds']}s", flush=True)
        grid.append(row)
        return model

    # Stage 1: regParam sweep at the default rank, for both targets (regParam matters most on sparse data)
    for target in ("raw", "residual"):
        for reg in floats(args.als_regs):
            trial(target, 10, reg)
    best1 = min(grid, key=lambda g: g["val_rmse"])
    # Stage 2: rank sweep at the best (target, regParam)
    for rank in [int(x) for x in args.als_ranks.split(",") if x]:
        if rank != 10:
            trial(best1["target"], rank, best1["regParam"])
    best = min(grid, key=lambda g: g["val_rmse"])
    save_csv(grid, os.path.join(out, "als_grid.csv"))

    # Test set: the original ml_model.py setting vs the tuned one (both refit on TRAIN, same rows)
    tests = []
    for name, (target, rank, reg) in [("ml_model.py original", ("raw", 10, 0.1)),
                                      ("tuned", (best["target"], best["rank"], best["regParam"]))]:
        res = evaluate(fit(target, rank, reg), target, test_b)
        tests.append({"setting": name, "target": target, "rank": rank, "regParam": reg,
                      "test_rmse": res["rmse"], "test_mae": res["mae"],
                      "test_global_mean_rmse": res["global_mean_rmse"],
                      "test_bias_rmse": res["bias_rmse"], "test_bias_mae": res["bias_mae"],
                      "test_rows_scored": res["rows_scored"]})
        print(f"[als] TEST {name}: RMSE {res['rmse']:.4f}  (global {res['global_mean_rmse']:.4f}, "
              f"bias {res['bias_rmse']:.4f})", flush=True)
    save_csv(tests, os.path.join(out, "als_test.csv"))
    for d in (data, train, train_b, val_b, test_b, b_u, b_i):
        d.unpersist()
    return {"train_ratings": n_train, "global_mean": mu, "best": best, "test": tests,
            "seconds": round(time.time() - t0, 1)}


# =====================================================================================
# Part 2: sentiment classifier
# =====================================================================================
def feature_stages(bigrams, idf, num_features):
    """Text -> sparse feature vector.
    RegexTokenizer lower-cases and splits on non-letters, so "Great!" and "great" are the same token
    (ml_model.py's Tokenizer only splits on spaces). No stop-word removal on purpose: the default
    list drops "not", "no", "don't", which carry most of the negative signal."""
    st = [RegexTokenizer(inputCol="full_review_text", outputCol="words", pattern="[^a-z0-9']+",
                         toLowercase=True, minTokenLength=1)]
    tokens = "words"
    if bigrams:   # "not good" becomes its own feature instead of looking like "good"
        # unigrams and bigrams share ONE hashed vector (keeps the width at num_features; two
        # separate 2^18 vectors made each LR task's gradient twice as big and ran out of memory)
        st += [NGram(n=2, inputCol="words", outputCol="bigrams"),
               SQLTransformer(statement="SELECT *, concat(words, bigrams) AS tokens FROM __THIS__")]
        tokens = "tokens"
    st.append(HashingTF(inputCol=tokens, outputCol="tf" if idf else "features", numFeatures=num_features))
    if idf:       # down-weight words that appear in most reviews ("movie", "the")
        st.append(IDF(inputCol="tf", outputCol="features", minDocFreq=5))
    return st


def original_pipeline():
    """Exactly ml_model.py's sentiment pipeline (label renamed, nothing else changed)."""
    return Pipeline(stages=[Tokenizer(inputCol="full_review_text", outputCol="words"),
                            HashingTF(inputCol="words", outputCol="features", numFeatures=10000),
                            LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)])


def clf_metrics(pred):
    """ROC-AUC, AUC-PR for the negative class, accuracy, per-class precision/recall/F1."""
    pred = pred.persist(StorageLevel.MEMORY_AND_DISK)
    roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
    # AUC-PR of the NEGATIVE (minority) class: flip the label and the score
    neg = pred.select((1 - F.col("label")).alias("label"),
                      vector_to_array("probability")[0].alias("rawPrediction"))
    pr_neg = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(neg)
    c = {(int(r["label"]), int(r["prediction"])): r["count"]
         for r in pred.groupBy("label", "prediction").count().collect()}
    pred.unpersist()
    n = sum(c.values())
    res = {"roc_auc": roc, "neg_auc_pr": pr_neg, "accuracy": (c.get((0, 0), 0) + c.get((1, 1), 0)) / n,
           "majority_accuracy": sum(v for (l, _), v in c.items() if l == 1) / n, "rows": n}
    for lab, nm in ((0, "neg"), (1, "pos")):
        tp, fp, fn = c.get((lab, lab), 0), c.get((1 - lab, lab), 0), c.get((lab, 1 - lab), 0)
        p_, r_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[f"{nm}_precision"], res[f"{nm}_recall"] = p_, r_
        res[f"{nm}_f1"] = 2 * p_ * r_ / max(p_ + r_, 1e-12)
    res["macro_f1"] = (res["neg_f1"] + res["pos_f1"]) / 2
    return res


def run_sentiment(spark, reviews, args, out):
    t0 = time.time()
    lab = (reviews.filter(F.col("sentiment").isNotNull())
                  .select(F.col("sentiment").cast("double").alias("label"),
                          F.coalesce("full_review_text", F.lit("")).alias("full_review_text")))
    train, val, test = lab.randomSplit([0.8, 0.1, 0.1], seed=args.seed)
    n_train = train.count()
    pos_rate = float(train.agg(F.avg("label")).first()[0])
    # class-balanced weights: each class contributes half the total weight
    w_pos, w_neg = 0.5 / pos_rate, 0.5 / (1 - pos_rate)
    weight = F.when(F.col("label") == 1, w_pos).otherwise(w_neg).alias("w")
    print(f"[sent] train {n_train:,} labelled reviews, {pos_rate:.1%} positive", flush=True)

    frac = min(1.0, args.tune_rows / max(n_train, 1))
    tune = train.sample(fraction=frac, seed=args.seed).select("*", weight) \
        .persist(StorageLevel.MEMORY_AND_DISK)
    val_w = val.select("*", weight).persist(StorageLevel.MEMORY_AND_DISK)
    print(f"[sent] grid on {tune.count():,} train rows, validation {val_w.count():,}", flush=True)

    grid = []
    for bigrams in (False, True):
        for idf in (False, True):
            # featurise once per feature setting and cache: LR then only re-reads vectors
            feat = Pipeline(stages=feature_stages(bigrams, idf, args.num_features)).fit(tune)
            ft = feat.transform(tune).select("label", "w", "features").persist(StorageLevel.MEMORY_AND_DISK)
            fv = feat.transform(val_w).select("label", "features").persist(StorageLevel.MEMORY_AND_DISK)
            ft.count()
            for reg in floats(args.lr_regs):
                for weighted in (False, True):
                    t = time.time()
                    lr = LogisticRegression(labelCol="label", regParam=reg, elasticNetParam=0.0,
                                            maxIter=args.lr_max_iter, **({"weightCol": "w"} if weighted else {}))
                    m = lr.fit(ft)
                    res = clf_metrics(m.transform(fv))
                    row = {"bigrams": bigrams, "idf": idf, "regParam": reg, "class_weighted": weighted,
                           "iterations": m.summary.totalIterations, **{f"val_{k}": v for k, v in res.items()},
                           "seconds": round(time.time() - t, 1)}
                    grid.append(row)
                    print(f"[sent] bigrams={bigrams!s:5} idf={idf!s:5} reg={reg:<6} weighted={weighted!s:5} "
                          f"negAUC-PR {res['neg_auc_pr']:.4f} ROC {res['roc_auc']:.4f} "
                          f"macroF1 {res['macro_f1']:.4f} ({row['seconds']}s)", flush=True)
            ft.unpersist()
            fv.unpersist()
    save_csv(grid, os.path.join(out, "sentiment_grid.csv"))
    best = max(grid, key=lambda g: g["val_neg_auc_pr"])
    tune.unpersist()
    val_w.unpersist()

    # Refit original and tuned settings on ALL of TRAIN, score once on TEST
    train_w = train.select("*", weight)
    tuned = Pipeline(stages=feature_stages(best["bigrams"], best["idf"], args.num_features) + [
        LogisticRegression(labelCol="label", regParam=best["regParam"], maxIter=args.lr_max_iter,
                           **({"weightCol": "w"} if best["class_weighted"] else {}))])
    tests = []
    for name, pipe in (("ml_model.py original", original_pipeline()), ("tuned", tuned)):
        t = time.time()
        model = pipe.fit(train_w)
        res = clf_metrics(model.transform(test))
        tests.append({"setting": name, **{f"test_{k}": v for k, v in res.items()},
                      "fit_seconds": round(time.time() - t, 1)})
        print(f"[sent] TEST {name}: negAUC-PR {res['neg_auc_pr']:.4f} ROC {res['roc_auc']:.4f} "
              f"acc {res['accuracy']:.4f} (majority {res['majority_accuracy']:.4f}) "
              f"neg F1 {res['neg_f1']:.4f}", flush=True)
    save_csv(tests, os.path.join(out, "sentiment_test.csv"))
    return {"train_rows": n_train, "positive_rate": pos_rate, "tune_rows": args.tune_rows,
            "best": best, "test": tests, "seconds": round(time.time() - t0, 1)}


def main():
    args = parse_args()
    if args.quick:
        args.data = args.data.rstrip("/") + "_quick"
        args.out = args.out.rstrip("/") + "_quick"
    os.makedirs(args.out, exist_ok=True)
    b = SparkSession.builder.appName("tune_ml_model")
    if args.local:
        b = b.master("local[8]").config("spark.driver.memory", "4g")
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir("/tmp/als_ckpt_" + os.environ.get("USER", "x"))  # ALS lineage

    reviews = spark.read.parquet(args.data.rstrip("/") + "/reviews")
    if not args.all_reviews:
        reviews = reviews.filter(F.col("verified_purchase"))
    info = {"data": args.data, "verified_only": not args.all_reviews, "seed": args.seed}
    path = os.path.join(args.out, "tuning_metrics.json")
    if os.path.exists(path):          # keep the other part's results when running one part
        with open(path) as f:
            info = {**json.load(f), **info}
    if args.part in ("als", "both"):
        info["als"] = run_als(spark, reviews, args, args.out)
    if args.part in ("sentiment", "both"):
        info["sentiment"] = run_sentiment(spark, reviews, args, args.out)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
