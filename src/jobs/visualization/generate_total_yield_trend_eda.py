#!/usr/bin/env python3
"""
Total Crop Yield Trend EDA - Crop Yield Prediction
Aggregates the master dataset to analyze historical yield trends, decadal distributions,
YoY growth rates, and state-level improvements, saving a multi-panel visualization
to eda/total_crop_yield_trends_dashboard.png.
"""

import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def main():
    # Initialize Spark Session optimized for memory usage (12GB RAM limit)
    spark = (
        SparkSession.builder.appName("TotalCropYieldTrendEDA")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    output_img_path = "eda/total_crop_yield_trends_dashboard.png"
    output_md_path = "eda/total_crop_yield_trends_summary.md"

    os.makedirs("eda", exist_ok=True)

    print("Loading master modeling dataset...")
    if not os.path.exists(master_modeling_path):
        print(f"❌ Error: Master dataset not found at {master_modeling_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(master_modeling_path)
    
    # 1. Overall and Top Crops Yield Trend over Years
    # Determine the top 5 crops by record volume to focus our analysis
    top_crops = ["WHEAT", "CORN", "SOYBEANS", "BARLEY", "OATS"]
    print(f"Aggregating annual yield trends for top crops: {top_crops}...")
    
    annual_crop_trends = (
        df.filter(F.col("crop").isin(top_crops))
        .groupBy("year", "crop")
        .agg(F.avg("yield_lb_acre").alias("avg_yield"))
        .orderBy("year", "crop")
        .toPandas()
    )
    
    overall_annual_trend = (
        df.groupBy("year")
        .agg(F.avg("yield_lb_acre").alias("avg_yield"))
        .orderBy("year")
        .toPandas()
    )

    # 2. Decadal Yield Distribution
    print("Preparing decadal yield distribution data...")
    decadal_df = df.filter(F.col("crop").isin(top_crops)).withColumn(
        "decade",
        F.when(F.col("year") < 2000, "1992-1999")
        .when(F.col("year") < 2010, "2000-2009")
        .when(F.col("year") < 2020, "2010-2019")
        .otherwise("2020-2021")
    )
    
    # Sample to avoid driver OOM for plotting box plots
    decadal_pd = (
        decadal_df.select("decade", "crop", "yield_lb_acre")
        .sample(False, 0.1, seed=42)
        .toPandas()
    )

    # 3. Year-over-Year Growth Rate
    print("Calculating Year-over-Year yield growth rates...")
    overall_annual_trend["yoy_growth_pct"] = overall_annual_trend["avg_yield"].pct_change() * 100
    overall_annual_trend["rolling_growth_5yr"] = overall_annual_trend["yoy_growth_pct"].rolling(5).mean()

    # 4. State-level Yield Improvement (1990s vs 2010s/2020s)
    print("Aggregating state-level yield gains...")
    state_early = (
        df.filter(F.col("year") < 2000)
        .groupBy("state")
        .agg(F.avg("yield_lb_acre").alias("avg_yield_early"), F.count("*").alias("count_early"))
        .filter("count_early > 100")
    )
    
    state_late = (
        df.filter(F.col("year") >= 2015)
        .groupBy("state")
        .agg(F.avg("yield_lb_acre").alias("avg_yield_late"), F.count("*").alias("count_late"))
        .filter("count_late > 100")
    )
    
    state_gains_pd = (
        state_early.join(state_late, on="state", how="inner")
        .withColumn("pct_gain", ((F.col("avg_yield_late") - F.col("avg_yield_early")) / F.col("avg_yield_early")) * 100)
        .orderBy(F.col("pct_gain").desc())
        .toPandas()
    )

    # Set styling
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Plot 1: Annual Yield Trends (Top Crops & Overall)
    ax_trend = axes[0, 0]
    sns.lineplot(
        data=annual_crop_trends,
        x="year",
        y="avg_yield",
        hue="crop",
        style="crop",
        markers=True,
        dashes=False,
        linewidth=2,
        palette="Set2",
        ax=ax_trend
    )
    # Overlay the overall average trend
    sns.lineplot(
        data=overall_annual_trend,
        x="year",
        y="avg_yield",
        color="black",
        linewidth=3.5,
        linestyle="--",
        label="OVERALL AVG",
        ax=ax_trend
    )
    ax_trend.set_title("Historical Crop Yield Trends (1992 - 2021)", fontsize=14, fontweight="bold", pad=12)
    ax_trend.set_xlabel("Year", fontsize=12)
    ax_trend.set_ylabel("Average Yield (lbs / acre)", fontsize=12)
    ax_trend.legend(title="Crop Type", loc="upper left")

    # Plot 2: Decadal Yield Boxplot
    ax_box = axes[0, 1]
    sns.boxplot(
        data=decadal_pd,
        x="decade",
        y="yield_lb_acre",
        hue="crop",
        palette="Pastel2",
        showfliers=False,
        ax=ax_box
    )
    ax_box.set_title("Decadal Yield Distributions for Top Crops (Excl. Outliers)", fontsize=14, fontweight="bold", pad=12)
    ax_box.set_xlabel("Decade", fontsize=12)
    ax_box.set_ylabel("Yield (lbs / acre)", fontsize=12)
    ax_box.legend(title="Crop Type", loc="upper right")

    # Plot 3: YoY Yield Growth Rate
    ax_growth = axes[1, 0]
    # Filter out first year since YoY growth is NaN
    growth_data = overall_annual_trend.dropna(subset=["yoy_growth_pct"])
    sns.barplot(
        data=growth_data,
        x="year",
        y="yoy_growth_pct",
        color="#3498DB",
        alpha=0.7,
        ax=ax_growth
    )
    # Add trendline
    ax_growth.plot(
        range(len(growth_data)),
        growth_data["rolling_growth_5yr"],
        color="#E74C3C",
        linewidth=2.5,
        label="5-Year Rolling Average"
    )
    ax_growth.set_title("Year-over-Year Overall Yield Growth Rate", fontsize=14, fontweight="bold", pad=12)
    ax_growth.set_xlabel("Year", fontsize=12)
    ax_growth.set_ylabel("YoY Yield Growth Rate (%)", fontsize=12)
    ax_growth.tick_params(axis='x', rotation=45)
    ax_growth.legend(loc="upper right")

    # Plot 4: Top 10 States by Crop Yield Gains
    ax_states = axes[1, 1]
    top_states_pd = state_gains_pd.head(10)
    sns.barplot(
        data=top_states_pd,
        x="pct_gain",
        y="state",
        palette="viridis",
        hue="state",
        legend=False,
        ax=ax_states
    )
    # Annotate percentage labels
    for p in ax_states.patches:
        width = p.get_width()
        ax_states.text(
            width + 0.5,
            p.get_y() + p.get_height() / 2,
            f"+{width:.1f}%",
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold"
        )
    ax_states.set_title("Top 10 US States by Yield Gain (1990s vs. 2015-2021)", fontsize=14, fontweight="bold", pad=12)
    ax_states.set_xlabel("Yield Growth (%)", fontsize=12)
    ax_states.set_ylabel("US State", fontsize=12)
    ax_states.set_xlim(0, max(top_states_pd["pct_gain"]) * 1.15)

    # Master Layout Adjustments
    plt.suptitle("US Agricultural Productivity: Total Crop Yield & Growth EDA", fontsize=18, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    print(f"Saving dashboard visualization to {output_img_path}...")
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print("Dashboard visualization saved successfully!")

    # Write summary stats markdown
    print(f"Writing statistical summary to {output_md_path}...")
    overall_mean = df.select(F.avg("yield_lb_acre")).collect()[0][0]
    total_obs = df.count()
    min_year = df.select(F.min("year")).collect()[0][0]
    max_year = df.select(F.max("year")).collect()[0][0]
    
    crop_stats = (
        df.groupBy("crop")
        .agg(
            F.avg("yield_lb_acre").alias("avg_yield"),
            F.stddev("yield_lb_acre").alias("std_yield"),
            F.count("*").alias("count")
        )
        .orderBy(F.col("avg_yield").desc())
        .toPandas()
    )

    with open(output_md_path, "w") as f:
        f.write("# Historical Total Crop Yield Trends: Statistical Summary\n\n")
        f.write(f"- **Total Observations in Dataset:** {total_obs:,} records\n")
        f.write(f"- **Dataset Historical Range:** {min_year} - {max_year}\n")
        f.write(f"- **Overall Mean Standardized Yield:** {overall_mean:.2f} lbs/acre\n\n")
        
        f.write("## 1. Top Crops Average Yield and Standard Deviation (lbs/acre)\n\n")
        f.write("| Crop | Avg Yield (lbs/acre) | Std Dev (lbs/acre) | Record Count |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        for _, row in crop_stats.iterrows():
            f.write(f"| **{row['crop']}** | {row['avg_yield']:.2f} | {row['std_yield']:.2f} | {row['count']:,} |\n")
        
        f.write("\n## 2. Decadal Progression of Overall Yields\n\n")
        decadal_stats = (
            decadal_df.groupBy("decade")
            .agg(F.avg("yield_lb_acre").alias("avg_yield"), F.count("*").alias("count"))
            .orderBy("decade")
            .toPandas()
        )
        f.write("| Decade | Avg Yield (lbs/acre) | Observations |\n")
        f.write("| :--- | :--- | :--- |\n")
        for _, row in decadal_stats.iterrows():
            f.write(f"| {row['decade']} | {row['avg_yield']:.2f} | {row['count']:,} |\n")
            
        f.write("\n## 3. Top 10 States with the Most Significant Yield Gains (1990s vs 2015-2021)\n\n")
        f.write("| Rank | State | Early Avg (lbs/acre) | Late Avg (lbs/acre) | Percent Gain (%) |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for idx, row in state_gains_pd.head(10).iterrows():
            f.write(f"| {idx+1} | {row['state'].upper()} | {row['avg_yield_early']:.2f} | {row['avg_yield_late']:.2f} | +{row['pct_gain']:.2f}% |\n")
            
    print("Statistical summary saved successfully!")
    spark.stop()

if __name__ == "__main__":
    main()
