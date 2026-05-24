#!/usr/bin/env python3
"""
Crop Counts Visualization - Crop Yield Prediction
Aggregates the master dataset to count the number of records for every crop type
and saves a horizontal bar chart to eda/crop_record_counts.png.
"""

import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def main():
    # Initialize Spark Session optimized for memory usage
    spark = (
        SparkSession.builder.appName("PlotCropCounts")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    output_img_path = "eda/crop_record_counts.png"

    os.makedirs("eda", exist_ok=True)

    print("Loading master modeling dataset...")
    if not os.path.exists(master_modeling_path):
        print(f"❌ Error: Master dataset not found at {master_modeling_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(master_modeling_path)
    
    print("Aggregating record counts per crop type...")
    # Group by crop, count, and sort in descending order
    crop_counts_pd = (
        df.groupBy("crop")
        .agg(F.count("*").alias("count"))
        .orderBy(F.col("count").desc())
        .toPandas()
    )
    
    total_records = crop_counts_pd["count"].sum()
    print(f"Aggregated {len(crop_counts_pd)} unique crops with {total_records:,} total records.")

    # Apply modern visualization settings
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 10))
    
    # Create horizontal bar plot with an elegant color palette
    ax = sns.barplot(
        data=crop_counts_pd,
        x="count",
        y="crop",
        palette="viridis",
        hue="crop",
        legend=False
    )
    
    # Add count values to the end of each bar
    for p in ax.patches:
        width = p.get_width()
        ax.text(
            width + (total_records * 0.005), # minor horizontal offset
            p.get_y() + p.get_height() / 2,
            f"{int(width):,}",
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold"
        )
        
    plt.title(f"Distribution of Crop Types in Master modeling Dataset\n(Total Records: {total_records:,})", fontsize=15, fontweight="bold", pad=15)
    plt.xlabel("Record Count (Number of Counties × Years)", fontsize=12)
    plt.ylabel("Crop Type", fontsize=12)
    plt.tight_layout()
    
    print(f"Saving final chart to {output_img_path}...")
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print("Crop counts visualization chart saved successfully!")

    spark.stop()

if __name__ == "__main__":
    main()
