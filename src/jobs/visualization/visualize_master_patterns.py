#!/usr/bin/env python3
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, round as spark_round

def main():
    # Initialize Spark Session optimized for memory constraints
    spark = (
        SparkSession.builder.appName("VisualizeMasterPatterns")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    output_img_path = "eda/master_modeling_patterns.png"

    # Ensure eda directory exists
    os.makedirs("eda", exist_ok=True)

    print("Loading master modeling dataset...")
    try:
        df = spark.read.parquet(master_modeling_path)
    except Exception as e:
        print(f"Error loading master dataset: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("Aggregating historical yield trends for major crops...")
    # Trend over years for the top 3 crops (Corn, Wheat, Soybeans)
    yield_trends_pd = (
        df.filter(col("crop").isin("WHEAT", "CORN", "SOYBEANS"))
        .groupBy("year", "crop")
        .agg(avg("yield_lb_acre").alias("avg_yield_lb"))
        .orderBy("year", "crop")
        .toPandas()
    )

    print("Aggregating Corn yield vs temperature bins...")
    # Binned average temperature vs Corn yield
    temp_bins_pd = (
        df.filter(col("crop") == "CORN")
        .withColumn("tavg_bin", spark_round(col("avg_tavg")))
        .groupBy("tavg_bin")
        .agg(avg("yield_lb_acre").alias("avg_yield_lb"), count("*").alias("count"))
        .filter("count > 100")  # Filter out sparse bins for statistical relevance
        .orderBy("tavg_bin")
        .toPandas()
    )

    print("Aggregating Corn yield vs precipitation bins...")
    # Binned annual precipitation (200mm increments) vs Corn yield
    prcp_bins_pd = (
        df.filter(col("crop") == "CORN")
        .withColumn("prcp_bin", spark_round(col("total_prcp") / 200.0) * 200.0)
        .groupBy("prcp_bin")
        .agg(avg("yield_lb_acre").alias("avg_yield_lb"), count("*").alias("count"))
        .filter("count > 50")  # Filter out sparse bins for statistical relevance
        .orderBy("prcp_bin")
        .toPandas()
    )

    print("Drawing sample to calculate feature correlations...")
    # Select numeric columns for correlation matrix
    numeric_cols = [
        "yield_lb_acre",
        "avg_soil_quality",
        "avg_drainage_score",
        "avg_tmax",
        "avg_tmin",
        "avg_tavg",
        "total_prcp"
    ]
    # Use a 10% seed-controlled sample to fit comfortably into driver memory
    corr_sample_pd = df.select(numeric_cols).sample(False, 0.1, seed=42).toPandas()
    corr_matrix = corr_sample_pd.corr()

    print("Generating chart with matplotlib/seaborn...")
    # Setup aesthetic preferences
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Historical Crop Yield Trends
    ax1 = axes[0, 0]
    sns.lineplot(
        data=yield_trends_pd, 
        x="year", 
        y="avg_yield_lb", 
        hue="crop", 
        marker="o", 
        linewidth=2.5,
        palette={"CORN": "#FF8C00", "WHEAT": "#1E90FF", "SOYBEANS": "#32CD32"},
        ax=ax1
    )
    ax1.set_title("Historical Crop Yield Trends (1992 - 2021)", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Year", fontsize=11)
    ax1.set_ylabel("Average Yield (lbs / acre)", fontsize=11)
    ax1.legend(title="Crop Type")

    # 2. Corn Yield vs Average Temperature
    ax2 = axes[0, 1]
    sns.regplot(
        data=temp_bins_pd,
        x="tavg_bin",
        y="avg_yield_lb",
        order=2,  # Quadratic fit to capture optimal range
        scatter_kws={"s": 50, "alpha": 0.7, "color": "#E74C3C"},
        line_kws={"color": "#C0392B", "linewidth": 2},
        ax=ax2
    )
    ax2.set_title("Corn Yield vs. Average Temperature (Optimal Range)", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Average Annual Temperature (°C)", fontsize=11)
    ax2.set_ylabel("Average Yield (lbs / acre)", fontsize=11)

    # 3. Corn Yield vs Annual Precipitation
    ax3 = axes[1, 0]
    sns.regplot(
        data=prcp_bins_pd,
        x="prcp_bin",
        y="avg_yield_lb",
        order=2,  # Quadratic fit to capture optimal water range
        scatter_kws={"s": 50, "alpha": 0.7, "color": "#3498DB"},
        line_kws={"color": "#2980B9", "linewidth": 2},
        ax=ax3
    )
    ax3.set_title("Corn Yield vs. Total Annual Precipitation", fontsize=13, fontweight="bold", pad=10)
    ax3.set_xlabel("Total Annual Precipitation (mm)", fontsize=11)
    ax3.set_ylabel("Average Yield (lbs / acre)", fontsize=11)

    # 4. Correlation Heatmap
    ax4 = axes[1, 1]
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        cmap="coolwarm", 
        fmt=".2f", 
        vmin=-1.0, 
        vmax=1.0, 
        square=True, 
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax4
    )
    ax4.set_title("Feature Correlation Matrix (10% Sample)", fontsize=13, fontweight="bold", pad=10)
    ax4.tick_params(labelsize=10)

    # Global title and adjustments
    plt.suptitle("Patterns & Weather Relationships in the Master Modeling Dataset", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    print(f"Saving final chart to {output_img_path}...")
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print("Chart saved successfully!")

    spark.stop()

if __name__ == "__main__":
    main()
