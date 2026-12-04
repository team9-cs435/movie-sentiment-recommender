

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
    .appName("ObservedProductAgeAnalysis")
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


# Define paths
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



print("\nReading review dataset...", flush=True)

# Read reviews from HDFS
reviews = spark.read.schema(schema).json(reviews_path)

print("Input Partitions:", reviews.rdd.getNumPartitions())

reviews = (
    reviews
    .withColumn(
        "year",F.year(F.from_unixtime(F.col("timestamp") / 1000)
        )
    )
    .filter(
        F.col("parent_asin").isNotNull()
        & F.col("year").between(1997, 2023)
        & F.col("rating").between(1, 5)
    )
    .drop("timestamp")
    .cache()
)

total_reviews = reviews.count()

print("Total valid reviews:", total_reviews)

if total_reviews == 0:
    spark.stop()
    raise RuntimeError("No valid reviews found.")


# find each product's first review year
print("\nFinding first review years...", flush=True)

first_review_year = (
    reviews
    .groupBy("parent_asin")
    .agg( F.min("year").alias("first_review_year"))
    
    .cache()
)

total_products = first_review_year.count()

print("Total unique products:", total_products)

first_review_year.show(10, truncate=False)


# create aother table by joining reviews with first review years
print("\nCalculating observed product age...", flush=True)

age_reviews = (
    reviews
    .join(
        first_review_year,
        on="parent_asin",
        how="inner"
    )
    .withColumn(
        "observed_age",
        F.col("year") - F.col("first_review_year")
    )
    .withColumn(
        "is_negative",
        F.when(
            F.col("rating") <= 2, 1
        ).otherwise(0)
    )
    .cache()
)


# check join table from above
quality = age_reviews.agg(

    F.count("*").alias("valid_age_reviews"),

    F.sum(
        F.when(
            F.col("observed_age") < 0, 1
        ).otherwise(0)
    ).alias("negative_age_reviews")

).first()

valid_age_reviews = quality.valid_age_reviews

negative_age_reviews = quality.negative_age_reviews

coverage_percentage = round(
    valid_age_reviews / total_reviews * 100,
    2
)

print("\nDATA QUALITY SUMMARY")

print("Total valid reviews:", total_reviews)
print("Total unique products:", total_products)
print("Reviews after age calculation:", valid_age_reviews)
print("Negative age reviews:", negative_age_reviews)
print("Dataset coverage:", coverage_percentage, "%")

if (
    negative_age_reviews != 0
    or valid_age_reviews != total_reviews
):
    spark.stop()
    raise RuntimeError("Product age validation failed.")

age_reviews.show(10, truncate=False)

reviews.unpersist()
first_review_year.unpersist()


# analyze each observed age
print("\nCalculating ratings by observed age...", flush=True)

age_summary = (
    age_reviews
    .groupBy("observed_age")
    .agg(
        F.count("*").alias("total_reviews"),

        F.countDistinct("parent_asin")
        .alias("total_products"),

        F.round(
            F.avg("rating"), 3
        ).alias("avg_rating"),

        F.round(
            F.avg("is_negative") * 100, 2
        ).alias("negative_percentage")
    )
    .withColumn(
        "reviews_per_active_product",
        F.round(
            F.col("total_reviews")
            / F.col("total_products"),
            2
        )
    )
    .orderBy("observed_age")
)


# create observed age groups
age_grouped = age_reviews.withColumn(

    "age_group",

    F.when(
        F.col("observed_age") <= 2,
        "0-2 years"
    )
    .when(
        F.col("observed_age") <= 5,
        "3-5 years"
    )
    .when(
        F.col("observed_age") <= 10,
        "6-10 years"
    )
    .otherwise("11+ years")
)


# calculate age group statistics
print("\nCalculating age group statistics...", flush=True)

age_group_summary = (
    age_grouped
    .groupBy("age_group")
    .agg(
        F.count("*").alias("total_reviews"),

        F.countDistinct("parent_asin")
        .alias("total_products"),

        F.round(
            F.avg("rating"), 3
        ).alias("avg_rating"),

        F.round(
            F.avg("is_negative") * 100, 2
        ).alias("negative_percentage")
    )
    .orderBy(
        F.when(
            F.col("age_group") == "0-2 years", 1
        )
        .when(
            F.col("age_group") == "3-5 years", 2
        )
        .when(
            F.col("age_group") == "6-10 years", 3
        )
        .otherwise(4)
    )
)


# calculate age-matched calendar-year statistics
print("\nCalculating age-matched yearly ratings...", flush=True)

age_year_summary = (
    age_grouped
    .groupBy("year", "age_group")
    .agg(
        F.count("*").alias("total_reviews"),

        F.countDistinct("parent_asin")
        .alias("total_products"),

        F.round(
            F.avg("rating"), 3
        ).alias("avg_rating"),

        F.round(
            F.avg("is_negative") * 100, 2
        ).alias("negative_percentage")
    )
    .orderBy("year", "age_group")
)


# Define CSV export function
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


# export individual age statistics
print("\nRATINGS BY OBSERVED AGE")

age_rows = save_csv(
    age_summary,
    "ratings_by_observed_age.csv"
)

print(
    f"{'Age':>4}"
    f"{'Reviews':>12}"
    f"{'Products':>12}"
    f"{'Avg Rating':>12}"
    f"{'Negative %':>12}"
    f"{'Reviews/Product':>18}"
)

for row in age_rows:

    print(
        f"{row.observed_age:>4}"
        f"{row.total_reviews:>12}"
        f"{row.total_products:>12}"
        f"{row.avg_rating:>12.3f}"
        f"{row.negative_percentage:>12.2f}"
        f"{row.reviews_per_active_product:>18.2f}"
    )


# export age group statistics
print("\nOBSERVED AGE GROUP SUMMARY")

group_rows = save_csv(
    age_group_summary,
    "observed_age_group_summary.csv"
)

print(
    f"{'Age Group':<12}"
    f"{'Reviews':>12}"
    f"{'Products':>12}"
    f"{'Avg Rating':>12}"
    f"{'Negative %':>12}"
)

for row in group_rows:

    print(
        f"{row.age_group:<12}"
        f"{row.total_reviews:>12}"
        f"{row.total_products:>12}"
        f"{row.avg_rating:>12.3f}"
        f"{row.negative_percentage:>12.2f}"
    )


# export age-matched yearly statistics
print("\nAGE-MATCHED YEARLY RATINGS")

year_rows = save_csv(
    age_year_summary,
    "observed_age_matched_yearly_ratings.csv"
)

print(
    f"{'Year':<6}"
    f"{'Age Group':<12}"
    f"{'Reviews':>12}"
    f"{'Products':>12}"
    f"{'Avg Rating':>12}"
    f"{'Negative %':>12}"
)

for row in year_rows:

    print(
        f"{row.year:<6}"
        f"{row.age_group:<12}"
        f"{row.total_reviews:>12}"
        f"{row.total_products:>12}"
        f"{row.avg_rating:>12.3f}"
        f"{row.negative_percentage:>12.2f}"
    )


# export data quality summary
quality_file = (
    table_dir / "observed_age_data_quality.csv"
)

with open(quality_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "total_valid_reviews",
        "total_products",
        "valid_age_reviews",
        "negative_age_reviews",
        "coverage_percentage"
    ])

    writer.writerow([
        total_reviews,
        total_products,
        valid_age_reviews,
        negative_age_reviews,
        coverage_percentage
    ])

print("\nResults saved to:", quality_file)



age_reviews.unpersist()

spark.stop()

elapsed_time = time.time() - start_time

print(f"\nExecution time: {elapsed_time:.2f} seconds")
