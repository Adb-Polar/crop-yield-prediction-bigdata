#!/usr/bin/env python3
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, round as spark_round

def main():
    # Configure Spark Session optimized for memory usage (12GB RAM, i3 processor limit)
    spark = (
        SparkSession.builder.appName("MergeAllData")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    crops_soil_path = "cleaned_data/crops_soil_joined_parquet"
    weather_path = "cleaned_data/weather_county_imputed_parquet"
    output_path = "cleaned_data/master_modeling_dataset_parquet"

    print("Loading datasets...")
    try:
        crops_soil_df = spark.read.parquet(crops_soil_path)
        weather_df = spark.read.parquet(weather_path)
    except Exception as e:
        print(f"Error loading datasets: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print(f"Crops-Soil dataset count: {crops_soil_df.count()}")
    print(f"Weather dataset count: {weather_df.count()}")

    # Rename join columns in weather df to avoid column name conflicts
    monthly_cols = []
    for m in range(1, 13):
        monthly_cols.append(f"tavg_{m:02d}")
        monthly_cols.append(f"prcp_{m:02d}")

    weather_select_df = weather_df.select(
        col("fips").alias("weather_fips"),
        col("year").alias("weather_year"),
        col("avg_tmax"),
        col("avg_tmin"),
        col("avg_tavg"),
        col("total_prcp"),
        *monthly_cols
    )

    print("Performing inner join of Crops-Soil and Imputed Weather datasets...")
    # Perform inner join on FIPS and year
    master_df = crops_soil_df.join(
        weather_select_df,
        (crops_soil_df.FIPS == weather_select_df.weather_fips) & 
        (crops_soil_df.year == weather_select_df.weather_year),
        how="inner"
    ).drop("weather_fips", "weather_year")

    total_records = master_df.count()
    print(f"Merged Master dataset count: {total_records}")

    print("\nMaster Dataset Schema:")
    master_df.printSchema()

    # Validate null rates for critical model features
    print("Verifying null rates for critical modeling columns...")
    check_cols = ["yield_lb_acre", "avg_soil_quality", "avg_tmax", "avg_tmin", "avg_tavg", "total_prcp"]
    null_counts = master_df.select(
        [spark_round(avg(col(c).isNull().cast("int")), 4).alias(c) for c in check_cols]
    ).collect()[0]

    print("\n" + "=" * 50)
    print("Verification - Null Rates in Master Modeling Dataset:")
    for c in check_cols:
        print(f"{c}: {null_counts[c] * 100:.2f}%")
    print("=" * 50)

    print(f"Writing final master dataset to Parquet: {output_path} ...")
    master_df.write.mode("overwrite").parquet(output_path)
    print("Master dataset saved successfully!")

    print("\nFirst 10 rows of master modeling dataset:")
    master_df.show(10, truncate=False)

    spark.stop()

if __name__ == "__main__":
    main()
