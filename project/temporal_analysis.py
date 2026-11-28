
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, LongType
)
from pathlib import Path
import csv
import time


start_time = time.time()


spark = (
    SparkSession.builder
    .appName("TemporalAnalysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("Spark Master:", spark.sparkContext.master)
print("Application ID:", spark.sparkContext.applicationId)
print("Default Parallelism:",
      spark.sparkContext.defaultParallelism)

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

# Read reviews from HDFS
reviews = spark.read.schema(schema).json(reviews_path)

print("Input Partitions:", reviews.rdd.getNumPartitions())

# convert time stamp into years for time analysis
reviews = reviews.withColumn(
    "year",
    F.year(F.from_unixtime(F.col("timestamp") / 1000))
)

# make sure data is relevant 
reviews = reviews.filter(
    F.col("parent_asin").isNotNull()
    & F.col("year").between(1997, 2023)
    & F.col("rating").between(1, 5)
)

# Identify negative reviews assumption <= 2 is low 3 is mid above 3 is positive
reviews = reviews.withColumn(
    "is_negative",
    F.when(F.col("rating") <= 2, 1).otherwise(0)
)

# Calculate yearly statistics
yearly_summary = (
    reviews.groupBy("year")
    .agg(
        F.count("*").alias("total_reviews"),

        F.round(
            F.avg("rating"), 3
        ).alias("avg_rating"),

        F.sum("is_negative").alias("low_reviews"),

        F.round(
            F.avg("is_negative") * 100, 2
        ).alias("low_rating_percentage")
    )
    .orderBy("year")
)


results = yearly_summary.collect()


print("\nYEARLY REVIEW SUMMARY")

print(
    f"{'Year':<8}"
    f"{'Reviews':>12}"
    f"{'Avg Rating':>15}"
    f"{'Low Reviews':>15}"
    f"{'Low Rating %':>15}"
)

for row in results:
    print(
        f"{row.year:<8}"
        f"{row.total_reviews:>12}"
        f"{row.avg_rating:>15.3f}"
        f"{row.low_reviews:>15}"
        f"{row.low_rating_percentage:>15.2f}"
    )

total_reviews = sum(row.total_reviews for row in results)

print("\nTotal valid reviews:", total_reviews)

# Export results to CSV
output_file = table_dir / "yearly_summary.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow(yearly_summary.columns)

    for row in results:
        writer.writerow(list(row))

print("Results saved to:", output_file)


spark.stop()


elapsed_time = time.time() - start_time

print(f"Execution time: {elapsed_time:.2f} seconds")
