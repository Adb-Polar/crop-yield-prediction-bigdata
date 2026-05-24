#!/usr/bin/env python3
import sys
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count

def slugify(text):
    # Convert spaces/special chars to underscores and make lowercase
    return re.sub(r'[^a-z0-9_]', '', text.lower().replace(' & ', '_').replace(' ', '_'))

def main():
    # Configure Spark Session optimized for local environment (12GB RAM, i3 limit)
    spark = (
        SparkSession.builder.appName("GenerateCropYieldMaps")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    shapefile_path = "raw_data/tl_2025_us_county/tl_2025_us_county.shp"
    output_dir = "eda/maps"
    
    os.makedirs(output_dir, exist_ok=True)

    print("Loading master modeling dataset...")
    try:
        df = spark.read.parquet(master_modeling_path)
    except Exception as e:
        print(f"Error loading master dataset: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("Identifying crops with at least 500 records...")
    crop_counts = (
        df.groupBy("crop")
        .agg(count("*").alias("count"))
        .filter("count >= 500")
        .orderBy("count", ascending=False)
        .collect()
    )
    
    crops_to_map = [row["crop"] for row in crop_counts]
    print(f"Found {len(crops_to_map)} crops to map: {crops_to_map}")

    print("Loading US county shapefile...")
    try:
        counties_gdf = gpd.read_file(shapefile_path)
    except Exception as e:
        print(f"Error reading shapefile: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Filter out non-continental US county FIPS
    counties_gdf["state_fp"] = counties_gdf["GEOID"].str[:2]
    non_continental = ["02", "15", "60", "66", "69", "72", "78"]
    counties_gdf = counties_gdf[~counties_gdf["state_fp"].isin(non_continental)]

    # Simplify shapefile geometries to render extremely fast
    print("Simplifying shapefile geometries for fast plotting...")
    counties_gdf["geometry"] = counties_gdf["geometry"].simplify(0.01)

    # Cache aggregated county yields for all target crops to speed up processing
    print("Aggregating county average yields by crop...")
    aggregated_df = (
        df.filter(col("crop").isin(crops_to_map))
        .groupBy("crop", "FIPS")
        .agg(avg("yield_lb_acre").alias("avg_yield"))
        .collect()
    )
    
    # Convert to Pandas
    aggregated_pd = pd.DataFrame([
        {"crop": row["crop"], "FIPS": row["FIPS"], "avg_yield": row["avg_yield"]}
        for row in aggregated_df
    ])

    print("Generating maps...")
    for idx, crop in enumerate(crops_to_map):
        crop_slug = slugify(crop)
        output_file = os.path.join(output_dir, f"us_{crop_slug}_yield_map.png")
        print(f"[{idx+1}/{len(crops_to_map)}] Mapping {crop} -> {output_file}...")

        # Filter yield data for this crop
        crop_yields = aggregated_pd[aggregated_pd["crop"] == crop]

        # Merge with shapefile
        merged_gdf = counties_gdf.merge(crop_yields, left_on="GEOID", right_on="FIPS", how="left")

        # Create plot
        fig, ax = plt.subplots(figsize=(15, 9))
        
        # Plot base map of all counties in light grey
        merged_gdf.plot(color="#EAEDED", edgecolor="#BDC3C7", linewidth=0.15, ax=ax)
        
        # Plot counties with crop yield data
        has_data = merged_gdf.dropna(subset=["avg_yield"])
        if len(has_data) > 0:
            has_data.plot(
                column="avg_yield",
                cmap="YlGn",  # Yellow-Green for agriculture
                linewidth=0.15,
                ax=ax,
                edgecolor="#2C3E50",
                legend=True,
                legend_kwds={
                    'label': f"Average {crop.title()} Yield (lbs / acre)", 
                    'orientation': "horizontal", 
                    'shrink': 0.6, 
                    'pad': 0.05
                }
            )

        ax.set_title(f"Geospatial Distribution of Average {crop.title()} Yields by County (1992 - 2021)", fontsize=16, fontweight="bold", pad=15)
        ax.axis("off")
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150)
        plt.close(fig)
        plt.close('all')

    print("\nAll crop yield maps successfully generated!")
    spark.stop()

if __name__ == "__main__":
    main()
