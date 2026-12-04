

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    LongType
)

from pathlib import Path
import csv
import time



start_time = time.time()

spark = (
    SparkSession.builder
    .appName("SameProductTemporalAnalysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Spark Master:", spark.sparkContext.master)
print("Application ID:", spark.sparkContext.applicationId)
print("Default Parallelism:", spark.sparkContext.defaultParallelism)

print(
    "Session Time Zone:",
    spark.conf.get("spark.sql.session.timeZone")
)


# define directories
base_dir = Path(__file__).resolve().parent

table_dir = base_dir / "results" / "tables"

table_dir.mkdir(parents=True, exist_ok=True)

reviews_path = (
    "hdfs:///TermProject/data_files/Movies_and_TV.jsonl"
)


# schema
schema = StructType([
    StructField("parent_asin", StringType(), True),
    StructField("rating", DoubleType(), True),
    StructField("timestamp", LongType(), True)
])


# Read reviews from HDFS
reviews = spark.read.schema(schema).json(reviews_path)

print("Input Partitions:", reviews.rdd.getNumPartitions())

# convert time stamp into years for time analysis
reviews = reviews.withColumn(
    "year",
    F.year(F.from_unixtime(F.col("timestamp") / 1000))
)

reviews = reviews.filter(
    F.col("parent_asin").isNotNull()
    & F.col("year").between(1997, 2023)
    & F.col("rating").between(1, 5)
)

reviews = reviews.withColumn(
    "is_negative",
    F.when(F.col("rating") <= 2, 1).otherwise(0)
)


# aggregate reviews by product and year that have more than 20 reviews
print("\nCalculating product-year ratings...", flush=True)

product_year_ratings = (
    reviews
    .groupBy("parent_asin", "year")
    .agg(
        F.count("*").alias("review_count"),
        F.avg("rating").alias("avg_rating"),
        F.avg("is_negative").alias("negative_rate")
    )
    .filter(F.col("review_count") >= 20)
    .cache()
)

total_product_years = product_year_ratings.count()

print("Qualifying product-year records:", total_product_years)


# identify products with 3 years of history or more
print("\nIdentifying qualifying products...", flush=True)

product_history = (
    product_year_ratings
    .groupBy("parent_asin")
    .agg(
        F.count("*").alias("years_observed"),
        F.min("year").alias("first_year"),
        F.max("year").alias("last_year"),
        F.sum("review_count").alias("total_reviews")
    )
    .filter(F.col("years_observed") >= 3)
    .cache()
)

total_products = product_history.count()

print("Qualifying products:", total_products)

if total_products == 0:
    spark.stop()
    raise RuntimeError("No qualifying products found.")


# keep only eligible product-year records
eligible_ratings = product_year_ratings.join(
    product_history.select("parent_asin"),
    on="parent_asin",
    how="inner"
)


# calculate regression slopes
print("\nCalculating product trends...", flush=True)

product_trends = (
    eligible_ratings
    .groupBy("parent_asin")
    .agg(
        F.regr_slope(
            F.col("avg_rating"),
            F.col("year")
        ).alias("rating_slope"),

        F.regr_slope(
            F.col("negative_rate"),
            F.col("year")
        ).alias("negative_slope")
    )
    .join(
        product_history,
        on="parent_asin",
        how="inner"
    )
)


# classify product trends
product_trends = product_trends.withColumn(
    "trend",
    F.when(
        F.col("rating_slope") < -0.01,
        "Declining"
    )
    .when(
        F.col("rating_slope") > 0.01,
        "Improving"
    )
    .otherwise("Stable")
).cache()

product_trends.count()

product_year_ratings.unpersist()
product_history.unpersist()


# calculate overall summary
summary = product_trends.agg(

    F.count("*").alias("total_products"),

    F.round(
        F.avg("rating_slope"), 6
    ).alias("mean_rating_slope"),

    F.round(
        F.expr("percentile_approx(rating_slope, 0.5)"),
        6
    ).alias("median_rating_slope"),

    F.round(
        F.avg("negative_slope") * 100, 6
    ).alias("negative_change_pp_per_year"),

    F.round(
        F.avg("years_observed"), 2
    ).alias("avg_years_observed"),

    F.sum("total_reviews").alias("total_reviews")
)


# calculate trend distribution
trend_counts = (
    product_trends
    .groupBy("trend")
    .count()
    .withColumn(
        "percentage",
        F.round(
            F.col("count") / total_products * 100,
            2
        )
    )
    .orderBy("trend")
)


# create rating slope histogram
slope_histogram = (
    product_trends
    .withColumn(
        "slope_bin",
        F.round(
            F.floor(F.col("rating_slope") / 0.025)
            * 0.025,
            3
        )
    )
    .groupBy("slope_bin")
    .count()
    .orderBy("slope_bin")
)


# create negative slope histogram
negative_histogram = (
    product_trends
    .withColumn(
        "negative_slope_pp",
        F.col("negative_slope") * 100
    )
    .withColumn(
        "slope_bin",
        F.floor(
            F.col("negative_slope_pp") / 0.5
        ) * 0.5
    )
    .groupBy("slope_bin")
    .count()
    .orderBy("slope_bin")
)


# export aggregated results
def save_csv(dataframe, filename):

    output_path = table_dir / filename

    rows = dataframe.collect()

    with open(output_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(dataframe.columns)

        for row in rows:
            writer.writerow(list(row))

    print("Results saved to:", output_path)

    return rows


print("\nSAME-PRODUCT SUMMARY")

summary_rows = save_csv(
    summary,
    "same_product_summary.csv"
)

for column, value in zip(summary.columns, summary_rows[0]):
    print(f"{column}: {value}")


print("\nPRODUCT TREND DISTRIBUTION")

trend_rows = save_csv(
    trend_counts,
    "product_trend_distribution.csv"
)

for row in trend_rows:
    print(
        f"{row.trend:<12}"
        f"{row['count']:>10}"
        f"{row.percentage:>10.2f}%"
    )


save_csv(
    slope_histogram,
    "product_rating_histogram.csv"
)

save_csv(
    negative_histogram,
    "product_negative_histogram.csv"
)



product_trends.unpersist()

spark.stop()

elapsed_time = time.time() - start_time

print(f"\nExecution time: {elapsed_time:.2f} seconds")
