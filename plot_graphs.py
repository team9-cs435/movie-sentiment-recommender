
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Step 1: Define directories
base_dir = Path(__file__).resolve().parent

table_dir = base_dir / "results" / "tables"
chart_dir = base_dir / "results" / "charts"

chart_dir.mkdir(parents=True, exist_ok=True)


# Step 2: Save graph
def save_chart(filename):

    plt.grid(alpha=0.25)
    plt.tight_layout()

    output_path = chart_dir / filename

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Chart saved:", output_path)


# Step 3: Plot Experiment 1
def plot_temporal_analysis():

    df = pd.read_csv(
        table_dir / "yearly_summary.csv"
    )

    # Graph 1: Average rating
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["year"],
        df["avg_rating"],
        marker="o"
    )

    plt.title("Average Review Rating Over Time")
    plt.xlabel("Year")
    plt.ylabel("Average Rating")
    plt.ylim(3.5, 5)

    save_chart("yearly_ratings.png")

    # Graph 2: Negative reviews
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["year"],
        df["low_rating_percentage"],
        marker="o"
    )

    plt.title("Percentage of Negative Reviews")
    plt.xlabel("Year")
    plt.ylabel("Negative Reviews (%)")
    plt.ylim(bottom=0)

    save_chart("yearly_negative_reviews.png")

    # Graph 3: Review volume
    plt.figure(figsize=(12, 6))

    plt.bar(
        df["year"],
        df["total_reviews"]
    )

    plt.title("Annual Review Volume")
    plt.xlabel("Year")
    plt.ylabel("Total Reviews")

    save_chart("yearly_review_counts.png")



# Plot Experiment 2
def plot_same_product_analysis():

    # Graph 4: Product trend distribution
    trends = pd.read_csv(
        table_dir / "product_trend_distribution.csv"
    )

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        trends["trend"],
        trends["percentage"],
        color=["firebrick", "seagreen", "gray"]
    )

    for bar, percentage in zip(
        bars,
        trends["percentage"]
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{percentage:.2f}%",
            ha="center"
        )

    plt.title("Same-Product Rating Trend Distribution")
    plt.xlabel("Product Trend")
    plt.ylabel("Percentage of Products")
    plt.ylim(0, 100)

    save_chart("product_trend_percentages.png")


    # Graph 5: Rating slope distribution
    ratings = pd.read_csv(
        table_dir / "product_rating_histogram.csv"
    )

    plt.figure(figsize=(12, 6))

    plt.bar(
        ratings["slope_bin"],
        ratings["count"],
        width=0.025,
        align="edge"
    )

    plt.axvline(
        x=0,
        color="red",
        linestyle="--",
        label="No Change"
    )

    plt.title("Distribution of Annual Product Rating Slopes")
    plt.xlabel("Rating Change per Year")
    plt.ylabel("Number of Products")
    plt.legend()

    save_chart("product_rating_slopes.png")


    # Graph 6: Negative review slope distribution
    negative = pd.read_csv(
        table_dir / "product_negative_histogram.csv"
    )

    plt.figure(figsize=(12, 6))

    plt.bar(
        negative["slope_bin"],
        negative["count"],
        width=0.5,
        align="edge"
    )

    plt.axvline(
        x=0,
        color="red",
        linestyle="--",
        label="No Change"
    )

    plt.title("Distribution of Negative Review Trends")
    plt.xlabel("Annual Change in Negative Reviews (pp)")
    plt.ylabel("Number of Products")
    plt.legend()

    save_chart("product_negative_slopes.png")


# Plot Experiment 3
def plot_observed_product_age_analysis():

    age = pd.read_csv(
        table_dir / "ratings_by_observed_age.csv"
    )

    groups = pd.read_csv(
        table_dir / "observed_age_group_summary.csv"
    )

    yearly = pd.read_csv(
        table_dir / "observed_age_matched_yearly_ratings.csv"
    )

    age = age.sort_values("observed_age")

    age_order = [
        "0-2 years",
        "3-5 years",
        "6-10 years",
        "11+ years"
    ]

    groups = (
        groups
        .set_index("age_group")
        .reindex(age_order)
        .reset_index()
    )


    # Graph 7: Rating by observed age
    plt.figure(figsize=(12, 6))

    plt.plot(
        age["observed_age"],
        age["avg_rating"],
        marker="o"
    )

    plt.title("Average Rating by Observed Product Age")
    plt.xlabel("Observed Product Age (Years)")
    plt.ylabel("Average Rating")
    plt.ylim(3.5, 5)

    save_chart("observed_age_rating.png")


    # Graph 8: Negative reviews by observed age
    plt.figure(figsize=(12, 6))

    plt.plot(
        age["observed_age"],
        age["negative_percentage"],
        marker="o"
    )

    plt.title("Negative Reviews by Observed Product Age")
    plt.xlabel("Observed Product Age (Years)")
    plt.ylabel("Negative Reviews (%)")
    plt.ylim(bottom=0)

    save_chart("observed_age_negative.png")


    # Graph 9: Review activity by observed age
    plt.figure(figsize=(12, 6))

    plt.plot(
        age["observed_age"],
        age["reviews_per_active_product"],
        marker="o"
    )

    plt.title("Review Activity by Observed Product Age")
    plt.xlabel("Observed Product Age (Years)")
    plt.ylabel("Reviews per Active Product")
    plt.ylim(bottom=0)

    save_chart("observed_age_activity.png")


    # Graph 10: Rating comparison by age group
    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        groups["age_group"],
        groups["avg_rating"]
    )

    for bar, rating in zip(
        bars,
        groups["avg_rating"]
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{rating:.3f}",
            ha="center"
        )

    plt.title("Average Rating by Observed Age Group")
    plt.xlabel("Observed Age Group")
    plt.ylabel("Average Rating")
    plt.ylim(0, 5)

    save_chart("observed_age_groups.png")


    # Exclude sparse year-age groups from graphs
    # Original CSV results remain unchanged.
    yearly = yearly[
        (yearly["total_reviews"] >= 100)
        & (yearly["total_products"] >= 20)
    ]


    # Graph 11: Age-matched yearly ratings
    plt.figure(figsize=(13, 7))

    for group in age_order:

        subset = yearly[
            yearly["age_group"] == group
        ].sort_values("year")

        plt.plot(
            subset["year"],
            subset["avg_rating"],
            marker="o",
            label=group
        )

    plt.title("Yearly Ratings by Observed Product Age Group")
    plt.xlabel("Calendar Year")
    plt.ylabel("Average Rating")
    plt.ylim(3.5, 5)
    plt.legend()

    save_chart("observed_age_matched_yearly.png")


    # Graph 12: Age-matched negative reviews
    plt.figure(figsize=(13, 7))

    for group in age_order:

        subset = yearly[
            yearly["age_group"] == group
        ].sort_values("year")

        plt.plot(
            subset["year"],
            subset["negative_percentage"],
            marker="o",
            label=group
        )

    plt.title("Yearly Negative Reviews by Observed Age Group")
    plt.xlabel("Calendar Year")
    plt.ylabel("Negative Reviews (%)")
    plt.ylim(bottom=0)
    plt.legend()

    save_chart("observed_age_matched_negative.png")


# Step 4: Main program
def main():

    print("Generating project graphs...")

    plot_temporal_analysis()
   
    plot_same_product_analysis()

    plot_observed_product_age_analysis()

    print("Graph generation completed.")


if __name__ == "__main__":
    main()
