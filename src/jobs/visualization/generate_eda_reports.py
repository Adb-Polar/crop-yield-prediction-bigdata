#!/usr/bin/env python3
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count

def main():
    # Initialize Spark Session optimized for memory usage (12GB RAM, i3 limit)
    spark = (
        SparkSession.builder.appName("GenerateEDAReports")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    shapefile_path = "raw_data/tl_2025_us_county/tl_2025_us_county.shp"
    
    os.makedirs("eda", exist_ok=True)

    print("Loading master modeling dataset...")
    try:
        df = spark.read.parquet(master_modeling_path)
    except Exception as e:
        print(f"Error loading master dataset: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("--- 1. Generating Crop Yield Distributions ---")
    # Retrieve yield details for the top 6 major crops
    target_crops = ["CORN", "WHEAT", "SOYBEANS", "OATS", "SORGHUM", "BARLEY"]
    yield_data_pd = (
        df.filter(col("crop").isin(target_crops))
        .select("crop", "yield_lb_acre")
        .sample(False, 0.2, seed=42) # Sample 20% to fit in driver memory easily
        .toPandas()
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6.5))
    
    # Create boxplot with modern palette
    sns.boxplot(
        data=yield_data_pd, 
        x="crop", 
        y="yield_lb_acre", 
        palette="viridis", 
        hue="crop", 
        legend=False,
        width=0.6,
        showfliers=False # Hide extreme outliers to focus on IQR
    )
    plt.title("Yield Distribution Profiles for Major US Crops", fontsize=15, fontweight="bold", pad=15)
    plt.xlabel("Crop Type", fontsize=12)
    plt.ylabel("Yield (lbs / acre)", fontsize=12)
    plt.tight_layout()
    plt.savefig("eda/crop_yield_distributions.png", dpi=200)
    plt.close()
    print("Saved crop yield distributions to eda/crop_yield_distributions.png")


    print("--- 2. Generating Soil Properties Analysis ---")
    # Sample soil variables from the master modeling dataset
    soil_data_pd = (
        df.select("avg_soil_quality", "avg_drainage_score")
        .distinct()
        .sample(False, 0.3, seed=42)
        .toPandas()
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Soil quality histogram
    sns.histplot(
        data=soil_data_pd, 
        x="avg_soil_quality", 
        kde=True, 
        color="#27AE60", 
        bins=30, 
        ax=ax1
    )
    ax1.set_title("Distribution of Average County Soil Quality", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Soil Quality Index", fontsize=11)
    ax1.set_ylabel("County Count", fontsize=11)

    # Soil quality vs drainage score
    sns.scatterplot(
        data=soil_data_pd, 
        x="avg_soil_quality", 
        y="avg_drainage_score", 
        color="#2980B9", 
        alpha=0.6,
        ax=ax2
    )
    ax2.set_title("Relationship: Soil Quality vs. Drainage Score", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Soil Quality Index", fontsize=11)
    ax2.set_ylabel("Average Drainage Score", fontsize=11)

    plt.suptitle("Soil Property Analysis Across US Counties", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("eda/soil_properties_analysis.png", dpi=200)
    plt.close()
    print("Saved soil analysis to eda/soil_properties_analysis.png")


    print("--- 3. Generating US Corn Yield Choropleth Map ---")
    # Aggregate average Corn yield by county FIPS code
    corn_yields_pd = (
        df.filter(col("crop") == "CORN")
        .groupBy("FIPS")
        .agg(avg("yield_lb_acre").alias("avg_corn_yield"))
        .toPandas()
    )

    print("Loading US county shapefile...")
    try:
        counties_gdf = gpd.read_file(shapefile_path)
    except Exception as e:
        print(f"Error reading shapefile for mapping: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Extract state FIPS prefix from GEOID to filter out non-continental US regions
    counties_gdf["state_fp"] = counties_gdf["GEOID"].str[:2]
    # Keep only continental US counties
    non_continental = ["02", "15", "60", "66", "69", "72", "78"]
    counties_gdf = counties_gdf[~counties_gdf["state_fp"].isin(non_continental)]

    # Simplify geometry for fast rendering
    counties_gdf["geometry"] = counties_gdf["geometry"].simplify(0.01)

    # Merge shapefile with aggregated yields
    merged_gdf = counties_gdf.merge(corn_yields_pd, left_on="GEOID", right_on="FIPS", how="left")

    # Plot the choropleth map
    plt.figure(figsize=(15, 9))
    fig, ax = plt.subplots(figsize=(15, 9))
    
    # Plot missing counties in light grey background
    merged_gdf.plot(color="#EAEDED", edgecolor="#BDC3C7", linewidth=0.2, ax=ax)
    
    # Plot matching yield data using a green-to-yellow colormap
    merged_gdf.dropna(subset=["avg_corn_yield"]).plot(
        column="avg_corn_yield",
        cmap="YlGn",
        linewidth=0.2,
        ax=ax,
        edgecolor="#2C3E50",
        legend=True,
        legend_kwds={'label': "Average Corn Yield (lbs / acre)", 'orientation': "horizontal", 'shrink': 0.6, 'pad': 0.05}
    )

    ax.set_title("Geospatial Distribution of Average Corn Yields by County (1992 - 2021)", fontsize=16, fontweight="bold", pad=15)
    ax.axis("off") # Hide grid lines and axis ticks for the map
    plt.tight_layout()
    plt.savefig("eda/us_corn_yield_map.png", dpi=200)
    plt.close()
    print("Saved choropleth map to eda/us_corn_yield_map.png")

    print("\nEDA report generation complete!")
    spark.stop()

if __name__ == "__main__":
    main()
