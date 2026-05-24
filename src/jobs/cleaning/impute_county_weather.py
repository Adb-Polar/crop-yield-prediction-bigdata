#!/usr/bin/env python3
import sys
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, coalesce, substring, lit, first, sum as spark_sum, round as spark_round

def main():
    # Prioritize memory management for 12GB RAM & i3 processor
    spark = (
        SparkSession.builder.appName("ImputeCountyWeather")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    input_path = "cleaned_data/weather_county_clean_parquet"
    output_path = "cleaned_data/weather_county_imputed_parquet"

    print(f"Reading aggregated county weather from {input_path}...")
    if not os.path.exists(input_path):
        print(f"❌ Error: Aggregated weather data not found at {input_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(input_path)

    # Extract state FIPS (first 2 digits of county FIPS)
    df = df.withColumn("state_fips", substring(col("fips"), 1, 2))

    # Calculate initial null counts
    total_records = df.count()
    print(f"Total input records at (fips, year, month) level: {total_records}")

    print("Step 1: Computing state-yearly-monthly average weather features...")
    state_yearly_avg = df.groupBy("state_fips", "year", "month").agg(
        spark_round(avg("avg_tmax"), 2).alias("state_avg_tmax"),
        spark_round(avg("avg_tmin"), 2).alias("state_avg_tmin"),
        spark_round(avg("avg_tavg"), 2).alias("state_avg_tavg"),
        spark_round(avg("total_prcp"), 2).alias("state_total_prcp")
    )

    print("Step 2: Computing global yearly-monthly average weather features (final fallback)...")
    global_yearly_avg = df.groupBy("year", "month").agg(
        spark_round(avg("avg_tmax"), 2).alias("global_avg_tmax"),
        spark_round(avg("avg_tmin"), 2).alias("global_avg_tmin"),
        spark_round(avg("avg_tavg"), 2).alias("global_avg_tavg"),
        spark_round(avg("total_prcp"), 2).alias("global_total_prcp")
    )

    print("Step 3: Performing joins for fallback data...")
    # Join state fallback
    joined_df = df.join(state_yearly_avg, on=["state_fips", "year", "month"], how="left")
    # Join global fallback
    joined_df = joined_df.join(global_yearly_avg, on=["year", "month"], how="left")

    print("Step 4: Imputing missing values using fallbacks...")
    imputed_df = joined_df.withColumn(
        "avg_tmax",
        coalesce(col("avg_tmax"), col("state_avg_tmax"), col("global_avg_tmax"))
    ).withColumn(
        "avg_tmin",
        coalesce(col("avg_tmin"), col("state_avg_tmin"), col("global_avg_tmin"))
    ).withColumn(
        "avg_tavg",
        coalesce(col("avg_tavg"), col("state_avg_tavg"), col("global_avg_tavg"))
    ).withColumn(
        "total_prcp",
        coalesce(col("total_prcp"), col("state_total_prcp"), col("global_total_prcp"), lit(0.0))
    )

    print("Step 5: Aggregating yearly statistics (for backward compatibility)...")
    yearly_df = imputed_df.groupBy("fips", "year").agg(
        spark_round(avg("avg_tmax"), 2).alias("avg_tmax"),
        spark_round(avg("avg_tmin"), 2).alias("avg_tmin"),
        spark_round(avg("avg_tavg"), 2).alias("avg_tavg"),
        spark_round(spark_sum("total_prcp"), 2).alias("total_prcp")
    )

    print("Step 6: Pivoting monthly statistics (generating 24 monthly columns)...")
    months_list = list(range(1, 13))
    pivoted_df = imputed_df.groupBy("fips", "year").pivot("month", months_list).agg(
        first("avg_tavg").alias("tavg"),
        first("total_prcp").alias("prcp")
    )

    # Rename pivoted columns to tavg_01..12 and prcp_01..12
    select_exprs = [
        col("fips").alias("p_fips"),
        col("year").alias("p_year")
    ]
    for m in range(1, 13):
        m_str = f"{m:02d}"
        select_exprs.append(col(f"{m}_tavg").alias(f"tavg_{m_str}"))
        select_exprs.append(col(f"{m}_prcp").alias(f"prcp_{m_str}"))

    pivoted_clean_df = pivoted_df.select(select_exprs)

    print("Step 7: Joining yearly and monthly pivoted datasets...")
    final_df = yearly_df.join(
        pivoted_clean_df,
        (yearly_df.fips == pivoted_clean_df.p_fips) & (yearly_df.year == pivoted_clean_df.p_year),
        how="inner"
    ).drop("p_fips", "p_year")

    # Count remaining nulls for verification
    print("Verifying remaining null records in final dataset...")
    check_cols = ["avg_tmax", "avg_tmin", "avg_tavg", "total_prcp", "tavg_07", "prcp_07"]
    null_counts = final_df.select(
        [spark_round(avg(col(c).isNull().cast("int")), 4).alias(c) for c in check_cols]
    ).collect()[0]

    print("\n" + "=" * 50)
    print("Verification - Remaining Null Rates after Imputation:")
    for c in check_cols:
        print(f"{c}: {null_counts[c] * 100:.2f}%")
    print("=" * 50)

    print(f"Step 8: Writing imputed dataset to {output_path}...")
    final_df.write.mode("overwrite").parquet(output_path)

    print("\nImputation and pivoting completed successfully!")
    print(f"Total aggregated county-yearly records: {final_df.count()}")
    final_df.orderBy("fips", "year").show(10, truncate=False)

    spark.stop()

if __name__ == "__main__":
    main()
