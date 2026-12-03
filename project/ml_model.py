

import math

import pyspark.sql
from pyspark.sql import functions as F
from pyspark.sql.functions import rand
from pyspark.sql.functions import lit
from pyspark import StorageLevel
from pyspark.sql.window import Window

spark = (
    pyspark.sql.SparkSession.builder
    .appName("Term Project")
    .getOrCreate()
)

spark.conf.set("spark.sql.caseSensitive", "true")
spark.conf.set("spark.sql.session.timeZone", "America/Denver")

spark.conf.set("spark.sql.shuffle.partitions", "200")

print("Shuffle partitions:",
      spark.conf.get("spark.sql.shuffle.partitions"),
      flush=True)

# Clean Dataset
raw_df = (
    spark.read.json(
        "hdfs:///TermProject/data_files/Movies_and_TV.jsonl"
    )
    .drop("images", "asin", "helpful_vote")
    .withColumn(
        "year",
        F.year(F.from_unixtime(F.col("timestamp") / 1000))  # we should preserve the timestamp and create a year column
    ) 
    #added a check on the data to be consistence with the other scripts
    .filter(
        F.col("parent_asin").isNotNull()
        & F.col("year").between(1997, 2023)
        & F.col("rating").between(1, 5)
    )
)


verified_df = (((raw_df.filter(F.col("verified_purchase") == True) #keep for now
               .withColumn("full_review_text",
                F.concat_ws(". ", F.col("title"), F.col("text"))))
               .withColumnRenamed("parent_asin", "movie_id"))
               .withColumnRenamed("user_id", "reviewer_id"))

verified_df = (verified_df.drop("verified_purchase", "title", "text"))

pos_df = (
    verified_df
    .filter(F.col("rating").isin(4.0, 5.0))
    .withColumn("sentiment", F.lit(1.0))
) #add additional sentiment column for Logistic Regression


neg_df = (
    verified_df
    .filter(F.col("rating").isin(1.0, 2.0))
    .withColumn("sentiment", F.lit(0.0))
)

neutral_df = verified_df.filter(F.col("rating") == 3.0)

sentiment_df = pos_df.unionByName(neg_df)

recs_df = sentiment_df.unionByName(neutral_df.withColumn("sentiment", lit(None)), allowMissingColumns=True)


# Dataset validation take this out later
print("\nDATASET VALIDATION")

total_valid = raw_df.count()

rating_counts = verified_df.agg(
    F.count("*").alias("verified"),
    F.sum(
        F.when(F.col("rating").isin(4.0, 5.0), 1)
        .otherwise(0)
    ).alias("positive"),
    F.sum(
        F.when(F.col("rating").isin(1.0, 2.0), 1)
        .otherwise(0)
    ).alias("negative"),
    F.sum(
        F.when(F.col("rating") == 3.0, 1)
        .otherwise(0)
    ).alias("neutral")
).first()

positive_count = rating_counts["positive"]
negative_count = rating_counts["negative"]
neutral_count = rating_counts["neutral"]

sentiment_count = positive_count + negative_count
recommendation_count = sentiment_count + neutral_count

print("Valid reviews:", total_valid)
print("Verified reviews:", rating_counts["verified"])
print("Positive reviews:", positive_count)
print("Negative reviews:", negative_count)
print("Neutral reviews:", neutral_count)
print("Sentiment dataset:", sentiment_count)
print("Recommendation dataset:", recommendation_count)

assert recommendation_count == rating_counts["verified"]

print("Dataset validation passed.")


meta_df = spark.read.json("hdfs:///TermProject/data_files/meta_Movies_and_TV.jsonl")

# For getting the movie covers
meta_df.select("images").printSchema() #this is just a check 

meta_df.select("images").show(5, truncate=False) #this is just a check

poster_lookup_df = (
    meta_df.select(
        F.col("parent_asin").alias("movie_id"),
        F.col("title").alias("movie_title"),
        F.col("images")
    )
    .withColumn(
        "poster_url",
        F.coalesce(
            # Try physical media fields first
            F.element_at(F.col("images"), 1).getItem("large"),
            F.element_at(F.col("images"), 1).getItem("hi_res"),
            # Fallback to Prime Video streaming resolution keys
            F.element_at(F.col("images"), 1).getItem("1080w"),
            F.element_at(F.col("images"), 1).getItem("1920w"),
            F.element_at(F.col("images"), 1).getItem("360w")
        )
    )
    # Filter out rows where no valid poster URL could be found
    .filter(F.col("poster_url").isNotNull())
    .select("movie_id", "movie_title", "poster_url")
)

meta_clean = (
    meta_df.select("parent_asin", "title", "price")
    .withColumnRenamed("title", "movie_title")
    .withColumnRenamed("parent_asin", "movie_id")
)

sentiment_joined = sentiment_df.join(meta_clean, on="movie_id", how="inner")

shuffled_sentiment_df = sentiment_joined.repartition(50, rand(seed=42))

train_df, test_df = shuffled_sentiment_df.randomSplit([0.8, 0.2], seed=42)

print("Sentiment Training Set Count:", train_df.count())
train_df.show(5, truncate=False)


# 1. Distributed ID Mapping for ALS

print("\nDISTRIBUTED ID MAPPING", flush=True)

recs_small_df = (
    recs_df
    .select("reviewer_id", "movie_id", "rating")
    .persist(StorageLevel.DISK_ONLY)
)

original_count = recs_small_df.count()

print("Original Recommendation Records:",
      original_count, flush=True)

missing_ids = recs_small_df.filter(
    F.col("reviewer_id").isNull() |
    F.col("movie_id").isNull()
).count()

if missing_ids > 0:
    raise ValueError(
        f"Found {missing_ids} records with missing IDs"
    )
    
# Create distributed reviewer mapping this replaces user_indexer.fit(recs_df)

unique_users = (
    recs_small_df
    .select("reviewer_id")
    .distinct()
    .repartition(100)
    .rdd
    .map(lambda row: row["reviewer_id"])
    .persist(StorageLevel.DISK_ONLY)
)

user_count = unique_users.count()

print("Unique Reviewers:", user_count, flush=True)

assert user_count <= 2147483648

user_mapping_df = (
    unique_users
    .zipWithIndex()
    .toDF(["reviewer_id", "user_idx"])
    .withColumn("user_idx", F.col("user_idx").cast("int"))
)

user_mapping_path = (
    "hdfs:///TermProject/features/user_mapping"
)

user_mapping_df.write.mode("overwrite").parquet(
    user_mapping_path
)

unique_users.unpersist()

user_mapping_df = spark.read.parquet(user_mapping_path)

print("User mapping saved.", flush=True)

# Create distributed movie mapping this replaces item_indexer.fit(indexed_recs_df)

unique_movies = (
    recs_small_df
    .select("movie_id")
    .distinct()
    .repartition(100)
    .rdd
    .map(lambda row: row["movie_id"])
    .persist(StorageLevel.DISK_ONLY)
)

movie_count = unique_movies.count()

print("Unique Movies:", movie_count, flush=True)

assert movie_count <= 2147483648

item_mapping_df = (
    unique_movies
    .zipWithIndex()
    .toDF(["movie_id", "item_idx"])
    .withColumn("item_idx", F.col("item_idx").cast("int"))
)

item_mapping_path = (
    "hdfs:///TermProject/features/item_mapping"
)

item_mapping_df.write.mode("overwrite").parquet(
    item_mapping_path
)

unique_movies.unpersist()

item_mapping_df = spark.read.parquet(item_mapping_path)

print("Movie mapping saved.", flush=True)


# Construct the ALS training matrix

als_training_df = (
    recs_small_df
    .join(user_mapping_df, on="reviewer_id", how="inner")
    .join(item_mapping_df, on="movie_id", how="inner")
    .select(
        "user_idx",
        "item_idx",
        F.col("rating").cast("float").alias("rating_float")
    )
)

# Save the ALS training matrix

als_matrix_path = (
    "hdfs:///TermProject/features/als_training_matrix"
)

als_training_df.write.mode("overwrite").parquet(
    als_matrix_path
)

als_training_df = spark.read.parquet(als_matrix_path)

als_count = als_training_df.count()

print("ALS Training Matrix Count:", als_count, flush=True)

assert original_count == als_count, (
    "ALS training matrix record count mismatch"
)

print("ALS matrix validation passed.", flush=True)

als_training_df.show(5)

recs_small_df.unpersist()

# Models are initialized and trained below.

# Cold-Start Fallback Table Generation
# Calculate log-scaled popularity score using rating counts and average ratings
cold_start_df = (
    meta_df
    .withColumn("exploded_category", F.explode_outer(F.col("categories")))
    .withColumn("popularity_score", F.log1p(F.col("rating_number")) * F.col("average_rating"))
    .withColumnRenamed("parent_asin", "movie_id")
)

# Rank top 10 items per category using window functions
window_spec = Window.partitionBy("exploded_category").orderBy(F.col("popularity_score").desc())

top_fallback_df = (
    cold_start_df
    .withColumn("rank", F.row_number().over(window_spec))
    .filter(F.col("rank") <= 10)
    .select("exploded_category", "movie_id", "title", "popularity_score", "rank")
)

print("Cold-Start Fallback Table Sample:")
top_fallback_df.show(5, truncate=False)

from pyspark.ml.recommendation import ALS

# Initialize ALS model
als = ALS(
    maxIter=10,
    regParam=0.1,
    userCol="user_idx",
    itemCol="item_idx",
    ratingCol="rating_float",
    coldStartStrategy="drop",
    nonnegative=True
)

# Train the model on the full recommendation matrix
# UPDATED: Train only after ALS initialization, then persist model and mappings.
print("\nSTARTING ALS MODEL TRAINING", flush=True)
als_model = als.fit(als_training_df)
print("ALS MODEL TRAINING COMPLETED", flush=True)
print("\nSAVING ALS MODEL", flush=True)
als_model.write().overwrite().save("hdfs:///TermProject/models/als_model")
user_mapping_df.write.mode("overwrite").parquet("hdfs:///TermProject/models/user_mapping")
item_mapping_df.write.mode("overwrite").parquet("hdfs:///TermProject/models/item_mapping")
print("ALS MODEL AND MAPPINGS SAVED", flush=True)


# Generate top 10 movie recommendations for all users
#user_recs = als_model.recommendForAllUsers(10)
#user_recs.show(5, truncate=False)

# Select 10 existing users for initial recommendation testing
sample_users = (
    als_training_df
    .select("user_idx")
    .distinct()
    .limit(10)
)

# Generate 10 movie recommendations for each selected user
user_recs = als_model.recommendForUserSubset(
    sample_users,
    10
)

# Display recommendation results
user_recs.show(10, truncate=False)

from pyspark.ml import Pipeline
from pyspark.ml.feature import HashingTF, Tokenizer
from pyspark.ml.classification import LogisticRegression

# Define NLP Feature Engineering & Classification Pipeline
tokenizer = Tokenizer(inputCol="full_review_text", outputCol="words")
hashingTF = HashingTF(inputCol="words", outputCol="features", numFeatures=10000)
lr = LogisticRegression(featuresCol="features", labelCol="sentiment", maxIter=10)

sentiment_pipeline = Pipeline(stages=[tokenizer, hashingTF, lr])

# Train the sentiment classifier on your 80% training split
# UPDATED: Save the complete fitted sentiment pipeline.
print("\nSTARTING SENTIMENT MODEL TRAINING", flush=True)
sentiment_model = sentiment_pipeline.fit(train_df)
print("SENTIMENT MODEL TRAINING COMPLETED", flush=True)
print("\nSAVING SENTIMENT MODEL", flush=True)
sentiment_model.write().overwrite().save("hdfs:///TermProject/models/sentiment_model")
print("SENTIMENT MODEL SAVED", flush=True)

# UPDATED: Restore held-out sentiment evaluation.
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator

predictions = (sentiment_model.transform(test_df)
    .select("sentiment", "prediction", "probability", "rawPrediction")
    .persist(StorageLevel.DISK_ONLY))
test_count = predictions.count()
print("Sentiment Test Records:", test_count, flush=True)
predictions.show(10, truncate=False)

print("\nCLASSIFICATION METRICS", flush=True)
for metric in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]:
    evaluator = MulticlassClassificationEvaluator(labelCol="sentiment", predictionCol="prediction", metricName=metric)
    print(f"{metric}: {evaluator.evaluate(predictions):.6f}", flush=True)

print("\nBINARY CLASSIFICATION METRICS", flush=True)
for metric in ["areaUnderROC", "areaUnderPR"]:
    evaluator = BinaryClassificationEvaluator(labelCol="sentiment", rawPredictionCol="rawPrediction", metricName=metric)
    print(f"{metric}: {evaluator.evaluate(predictions):.6f}", flush=True)

print("\nCONFUSION MATRIX", flush=True)
(predictions.groupBy("sentiment", "prediction").count()
    .groupBy("sentiment").pivot("prediction", [0.0, 1.0]).sum("count")
    .fillna(0).orderBy("sentiment").show())

print("\nPER-CLASS METRICS", flush=True)
for label in [0.0, 1.0]:
    print("Negative Sentiment" if label == 0.0 else "Positive Sentiment")
    for metric in ["precisionByLabel", "recallByLabel", "fMeasureByLabel"]:
        evaluator = MulticlassClassificationEvaluator(labelCol="sentiment", predictionCol="prediction", metricName=metric, metricLabel=label)
        print(f"{metric}: {evaluator.evaluate(predictions):.6f}", flush=True)

majority_class = (train_df.groupBy("sentiment").count()
    .orderBy(F.desc("count"), F.asc("sentiment")).first()["sentiment"])
baseline_accuracy = predictions.filter(F.col("sentiment") == majority_class).count() / test_count
model_accuracy = MulticlassClassificationEvaluator(labelCol="sentiment", predictionCol="prediction", metricName="accuracy").evaluate(predictions)
print("Majority Class:", majority_class)
print(f"Baseline Accuracy: {baseline_accuracy:.6f}")
print(f"Model Accuracy: {model_accuracy:.6f}")
print(f"Accuracy Improvement: {(model_accuracy - baseline_accuracy) * 100:.4f} percentage points")
predictions.unpersist()
print("SENTIMENT MODEL EVALUATION COMPLETED", flush=True)
spark.stop()
