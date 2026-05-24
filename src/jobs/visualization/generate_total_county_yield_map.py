#!/usr/bin/env python3
import sys
import os
import matplotlib.pyplot as plt
import geopandas as gpd
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, avg

def main():
    # Initialize Spark Session optimized for memory usage (12GB RAM, i3 limit)
    spark = (
        SparkSession.builder.appName("GenerateTotalCountyYieldMap")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    shapefile_path = "raw_data/tl_2025_us_county/tl_2025_us_county.shp"
    output_img_path = "eda/us_total_county_yield_map.png"

    os.makedirs("eda", exist_ok=True)

    print("Loading master modeling dataset...")
    try:
        df = spark.read.parquet(master_modeling_path)
    except Exception as e:
        print(f"Error loading master dataset: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("Calculating average annual total yields per county...")
    # Step 1: Sum crop yields per county and year
    yearly_county_sum = (
        df.groupBy("FIPS", "year")
        .agg(spark_sum("yield_lb_acre").alias("total_yield_year"))
    )

    # Step 2: Average those annual sums over the years 1992-2021
    county_avg_total_yield = (
        yearly_county_sum.groupBy("FIPS")
        .agg(avg("total_yield_year").alias("avg_annual_total_yield"))
        .toPandas()
    )

    print(f"Computed total productivity for {len(county_avg_total_yield)} counties.")

    print("Loading US county shapefile...")
    try:
        counties_gdf = gpd.read_file(shapefile_path)
    except Exception as e:
        print(f"Error reading shapefile: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Extract state FIPS and keep only continental US
    counties_gdf["state_fp"] = counties_gdf["GEOID"].str[:2]
    non_continental = ["02", "15", "60", "66", "69", "72", "78"]
    counties_gdf = counties_gdf[~counties_gdf["state_fp"].isin(non_continental)]

    # Simplify shapefile geometries to render fast
    print("Simplifying shapefile geometries for fast plotting...")
    counties_gdf["geometry"] = counties_gdf["geometry"].simplify(0.01)

    # Merge shapefile with aggregated yields
    merged_gdf = counties_gdf.merge(county_avg_total_yield, left_on="GEOID", right_on="FIPS", how="left")

    print("Generating choropleth map...")
    fig, ax = plt.subplots(figsize=(15, 9))
    
    # Plot background for all counties
    merged_gdf.plot(color="#EAEDED", edgecolor="#BDC3C7", linewidth=0.15, ax=ax)
    
    # Plot productivity map
    has_data = merged_gdf.dropna(subset=["avg_annual_total_yield"])
    if len(has_data) > 0:
        has_data.plot(
            column="avg_annual_total_yield",
            cmap="YlGn",  # Yellow-Green for agriculture
            linewidth=0.15,
            ax=ax,
            edgecolor="#2C3E50",
            legend=True,
            legend_kwds={
                'label': "Average Annual Total Yield Productivity (lbs / acre / year)", 
                'orientation': "horizontal", 
                'shrink': 0.6, 
                'pad': 0.05
            }
        )

    ax.set_title("Overall Agricultural Yield Productivity by US County (1992 - 2021)", fontsize=16, fontweight="bold", pad=15)
    ax.axis("off")
    
    plt.tight_layout()
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print(f"Map successfully generated and saved to {output_img_path}!")

    spark.stop()

if __name__ == "__main__":
    main()
