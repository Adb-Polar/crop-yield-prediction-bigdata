from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def main():
    # Initialize Spark Session optimized for memory usage
    spark = (
        SparkSession.builder.appName("JoinCropsAndSoil")
        .config("spark.driver.memory", "6g")
        .config("spark.executor.memory", "6g")
        .config("spark.sql.shuffle.partitions", "8")
        .master("local[3]")
        .getOrCreate()
    )

    crops_path = "cleaned_data/crops_clean_parquet"
    soil_path = "cleaned_data/soil_with_fips_parquet"
    output_path = "cleaned_data/crops_soil_joined_parquet"

    print("Loading datasets...")
    crops_df = spark.read.parquet(crops_path)
    soil_df = spark.read.parquet(soil_path)

    print(f"Crops dataset count: {crops_df.count()}")
    print(f"Soil dataset count: {soil_df.count()}")

    # Select relevant columns and clean up column names to avoid duplication after join
    # Crops: year, state, county, crop, yield, unit, FIPS
    # Soil: FIPS_5_digit, avg_soil_quality, avg_drainage_score, soil_samples, dominant_soil
    soil_select_df = soil_df.select(
        F.col("FIPS_5_digit").alias("soil_FIPS_5_digit"),
        "avg_soil_quality",
        "avg_drainage_score",
        "soil_samples",
        "dominant_soil"
    )

    print("Performing broadcast left join of crops and soil datasets...")
    # Using broadcast join since the soil dataset is very small compared to the crops dataset
    joined_df = crops_df.join(
        F.broadcast(soil_select_df),
        crops_df.FIPS == soil_select_df.soil_FIPS_5_digit,
        how="left"
    ).drop("soil_FIPS_5_digit") # drop the redundant join key column

    print(f"Joined dataset count: {joined_df.count()}")
    print("\nJoined Dataset Schema:")
    joined_df.printSchema()

    print("\nFirst 10 rows of joined dataset:")
    joined_df.show(10, truncate=False)

    print(f"Saving joined dataset to Parquet: {output_path} ...")
    joined_df.write.mode("overwrite").parquet(output_path)
    print("Saving complete!")

    spark.stop()

if __name__ == "__main__":
    main()
