#!/usr/bin/env python3
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, when, substring, concat, lit, lpad, expr

def main():
    # Initialize Spark Session optimized for memory usage (12GB RAM, i3 limit)
    spark = (
        SparkSession.builder.appName("VisualizeBeforeAfterCleaning")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    # File paths
    crops_raw_path = "raw_data/parquet/crops_raw_parquet"
    crops_clean_path = "cleaned_data/crops_clean_parquet"
    soil_with_fips_path = "cleaned_data/soil_with_fips_parquet"
    weather_clean_path = "cleaned_data/weather_county_clean_parquet"
    weather_imputed_path = "cleaned_data/weather_county_imputed_parquet"
    output_img_path = "eda/before_after_cleaning_comparison.png"

    os.makedirs("eda", exist_ok=True)

    print("--- 1. Processing Weather Data Before vs. After Imputation ---")
    try:
        weather_clean_df = spark.read.parquet(weather_clean_path)
        weather_imputed_df = spark.read.parquet(weather_imputed_path)
    except Exception as e:
        print(f"Error loading weather datasets: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    weather_cols = ["avg_tmax", "avg_tmin", "avg_tavg", "total_prcp"]
    
    # Calculate null rates before imputation
    null_rates_before = weather_clean_df.select(
        [avg(col(c).isNull().cast("double")).alias(c) for c in weather_cols]
    ).collect()[0]

    # Calculate null rates after imputation
    null_rates_after = weather_imputed_df.select(
        [avg(col(c).isNull().cast("double")).alias(c) for c in weather_cols]
    ).collect()[0]

    weather_comparison_data = []
    for c in weather_cols:
        weather_comparison_data.append({"Variable": c, "Null Rate (%)": null_rates_before[c] * 100, "Stage": "Before (Aggregated)"})
        weather_comparison_data.append({"Variable": c, "Null Rate (%)": null_rates_after[c] * 100, "Stage": "After (Imputed)"})
    weather_comparison_pd = pd.DataFrame(weather_comparison_data)

    print("--- 2. Processing Crop Data Unit Standardization ---")
    try:
        crops_raw_df = spark.read.parquet(crops_raw_path)
        crops_clean_df = spark.read.parquet(crops_clean_path)
    except Exception as e:
        print(f"Error loading crops datasets: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Get raw units count
    raw_units_pd = crops_raw_df.groupBy("UNIT_DESC").count().orderBy("count", ascending=False).limit(5).toPandas()
    
    # Add a row for cleaned crop units (which are 100% LB / ACRE)
    clean_units_count = crops_clean_df.count()
    crop_units_pd = pd.DataFrame([
        {"Unit": row["UNIT_DESC"], "Count": row["count"], "Stage": "Raw Data"}
        for _, row in raw_units_pd.iterrows()
    ] + [
        {"Unit": "LB / ACRE", "Count": clean_units_count, "Stage": "Cleaned Data"}
    ])

    print("--- 3. Processing Soil FIPS Mapping Impact ---")
    try:
        soil_with_fips_df = spark.read.parquet(soil_with_fips_path)
    except Exception as e:
        print(f"Error loading soil dataset: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Create uncorrected FIPS using the numeric part of areasymbol (last 3 chars)
    # E.g. AK651 -> state_fips ("02") + "651" = "02651"
    soil_keys_df = soil_with_fips_df.select(
        col("FIPS_5_digit").alias("corrected_fips"),
        concat(col("state_fips"), lpad(substring(col("FIPS"), -3, 3), 3, "0")).alias("uncorrected_fips")
    ).distinct()

    # Join crops clean with soil on corrected vs uncorrected FIPS
    # Select small sample of crops to speed up join and stay within memory limits
    crops_sample = crops_clean_df.select("FIPS").sample(False, 0.05, seed=42)

    corrected_matches = crops_sample.join(soil_keys_df, crops_sample.FIPS == soil_keys_df.corrected_fips, how="inner").count()
    uncorrected_matches = crops_sample.join(soil_keys_df, crops_sample.FIPS == soil_keys_df.uncorrected_fips, how="inner").count()
    total_crops_sample = crops_sample.count()

    soil_comparison_pd = pd.DataFrame([
        {"FIPS Mapping": "Uncorrected Key\n(Areasymbol Part)", "Match Rate (%)": (uncorrected_matches / total_crops_sample) * 100},
        {"FIPS Mapping": "Corrected Key\n(Real County FIPS)", "Match Rate (%)": (corrected_matches / total_crops_sample) * 100}
    ])

    print("--- 4. Generating Visualization Chart ---")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Plot 1: Crop Units Standardization
    ax1 = axes[0]
    sns.barplot(
        data=crop_units_pd, 
        x="Unit", 
        y="Count", 
        hue="Stage",
        palette={"Raw Data": "#95A5A6", "Cleaned Data": "#2ECC71"},
        ax=ax1
    )
    ax1.set_title("A. Crop Yield Units Standardization", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Unit Type", fontsize=11)
    ax1.set_ylabel("Record Count", fontsize=11)
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend(title="Dataset Stage")

    # Plot 2: Weather Imputation Null Rates
    ax2 = axes[1]
    sns.barplot(
        data=weather_comparison_pd, 
        x="Variable", 
        y="Null Rate (%)", 
        hue="Stage",
        palette={"Before (Aggregated)": "#E74C3C", "After (Imputed)": "#2ECC71"},
        ax=ax2
    )
    ax2.set_title("B. Weather Missingness Rate Comparison", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Weather Feature", fontsize=11)
    ax2.set_ylabel("Null Value Rate (%)", fontsize=11)
    ax2.set_ylim(0, max(weather_comparison_pd["Null Rate (%)"]) + 5)
    ax2.legend(title="Imputation Stage")

    # Plot 3: Soil FIPS Mapping Match Rate
    ax3 = axes[2]
    sns.barplot(
        data=soil_comparison_pd, 
        x="FIPS Mapping", 
        y="Match Rate (%)", 
        palette=["#E74C3C", "#2ECC71"],
        ax=ax3
    )
    # Add values on top of bars
    for index, row in soil_comparison_pd.iterrows():
        ax3.text(index, row["Match Rate (%)"] + 1, f'{row["Match Rate (%)"]:.2f}%', color='black', ha="center", fontweight='bold')
    ax3.set_title("C. Soil-Crops FIPS Matching Rate", fontsize=13, fontweight="bold", pad=10)
    ax3.set_xlabel("FIPS Derivation Method", fontsize=11)
    ax3.set_ylabel("Successful Soil Match Rate (%)", fontsize=11)
    ax3.set_ylim(0, 110)

    # Set overall title
    plt.suptitle("Before vs. After Cleaning Data Quality Improvements", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    print(f"Saving chart to {output_img_path}...")
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print("Visualization chart generated and saved successfully!")

    spark.stop()

if __name__ == "__main__":
    main()
