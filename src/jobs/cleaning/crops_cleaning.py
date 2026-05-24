import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

#  Schema import
from src.schemas.raw_crops_schema import raw_crops_schema

spark = (
    SparkSession.builder.appName("DataCleaning")
    .config("spark.driver.memory", "6g")
    .config("spark.executor.memory", "6g")
    .config("spark.sql.shuffle.partitions", "8")
    .master("local[3]")
    .getOrCreate()
)


crops_raw_path = "raw_data/crops_large.txt"
crops_parquet_path = "raw_data/parquet/crops_raw_parquet"
crops_clean_parquet_path = "cleaned_data/crops_clean_parquet"

# Reading the raw crops data with the defined schema
if not os.path.exists(crops_parquet_path + "/_SUCCESS"):
    crops_csv_df = spark.read.csv(
        crops_raw_path, header=True, schema=raw_crops_schema, sep="\t"
    )
    crops_csv_df.write.mode("overwrite").parquet(crops_parquet_path)

crops_raw_df = spark.read.parquet(crops_parquet_path).select(
    F.col("YEAR").alias("year"),
    F.col("STATE_NAME").alias("state"),
    F.col("COUNTY_NAME").alias("county"),
    F.col("COMMODITY_DESC").alias("crop"),
    F.col("VALUE").alias("yield"),
    F.col("UNIT_DESC").alias("unit"),
    F.col("STATE_FIPS_CODE"),
    F.col("COUNTY_CODE"),
)

# Show original data counts and a sample of the raw crops data
print(f"Original crops data count: {crops_raw_df.count()}")
print("\n--- First 10 rows of RAW Crops Data ---")
crops_raw_df.show(10)

# Step 2: Clean the 'yield' values and cast it to double
crops_clean_df = crops_raw_df.withColumn(
    "yield", F.regexp_replace(F.col("yield"), ",", "").try_cast("double")
).withColumn(
    "FIPS", F.concat_ws("", F.lpad(F.col("STATE_FIPS_CODE"), 2, "0"), F.lpad(F.col("COUNTY_CODE"), 3, "0"))
)

# Step 2.5: Apply unit conversion to standardize yield values to LB / ACRE
print("Applying unit conversion to yield...")
clean_unit = F.upper(F.trim(F.col("unit")))
crop_name = F.upper(F.trim(F.col("crop")))

# Standard bushel weights (in lbs) for major crops
bushel_weights = {
    "WHEAT": 60.0,
    "CORN": 56.0,
    "SOYBEANS": 60.0,
    "BARLEY": 48.0,
    "OATS": 32.0,
    "SORGHUM": 56.0,
    "RYE": 56.0,
    "FLAXSEED": 56.0,
    "PEACHES": 48.0
}

# Standard box weights (in lbs) for citrus
box_weights = {
    "ORANGES": 90.0,
    "GRAPEFRUIT": 80.0,
    "LEMONS": 76.0,
    "TANGERINES": 80.0,
    "TANGELOS": 90.0
}

# Construct multiplier column based on units
multiplier = F.when(
    clean_unit.isin("TONS / ACRE", "TONS / ACRE, DRY BASIS", "TONS / ACRE, FRESH BASIS",
                    "TONS / ACRE, IN SHELL BASIS", "TONS / NET PLANTED ACRE"),
    2000.0
).when(
    clean_unit.isin("CWT / ACRE", "CWT / NET PLANTED ACRE"),
    100.0
).when(
    clean_unit.isin("LB / ACRE", "LBS / ACRE", "LB / NET PLANTED ACRE", "LB / ACRE, CHERRY BASIS"),
    1.0
).when(
    clean_unit == "BARRELS / ACRE",  # Cranberries
    100.0
)

# Bushel-based units: BU / ACRE, BU / NET PLANTED ACRE, BU / PLANTED ACRE
is_bushel = clean_unit.isin("BU / ACRE", "BU / NET PLANTED ACRE", "BU / PLANTED ACRE")
for crop, weight in bushel_weights.items():
    multiplier = multiplier.when(is_bushel & (crop_name == crop), weight)

# Box-based units: BOXES / ACRE
is_box = (clean_unit == "BOXES / ACRE")
for crop, weight in box_weights.items():
    multiplier = multiplier.when(is_box & (crop_name == crop), weight)

crops_clean_df = crops_clean_df.withColumn("multiplier", multiplier)

# Filter out rows that cannot be converted to LB / ACRE
crops_clean_df = crops_clean_df.dropna(subset=["multiplier"])

# Compute standardized yield column
crops_clean_df = crops_clean_df.withColumn(
    "yield_lb_acre",
    F.col("yield") * F.col("multiplier")
)

# Step 3: Drop rows where county or yield or FIPS is null
crops_clean_df = crops_clean_df.dropna(subset=["county", "yield", "FIPS"])

# Step 3.5: Remove yield outliers per crop using the IQR method
print("Removing yield outliers using IQR method per crop...")
original_count = crops_clean_df.count()
crop_bounds = crops_clean_df.groupBy("crop").agg(
    F.percentile_approx("yield_lb_acre", 0.25).alias("q1"),
    F.percentile_approx("yield_lb_acre", 0.75).alias("q3")
).withColumn("iqr", F.col("q3") - F.col("q1")) \
 .withColumn("lower_bound", F.col("q1") - 1.5 * F.col("iqr")) \
 .withColumn("upper_bound", F.col("q3") + 1.5 * F.col("iqr"))

crops_clean_df = crops_clean_df.join(F.broadcast(crop_bounds), on="crop", how="inner") \
    .filter((F.col("yield_lb_acre") >= F.col("lower_bound")) & 
            (F.col("yield_lb_acre") <= F.col("upper_bound"))) \
    .drop("q1", "q3", "iqr", "lower_bound", "upper_bound")

filtered_count = crops_clean_df.count()
print(f"Removed {original_count - filtered_count:,} crop yield outlier records.")

crops_clean_df = crops_clean_df.sortWithinPartitions("year", "state")

print(f"Cleaned crops data count (after unit conversion): {crops_clean_df.count()}")
print("\n--- First 10 rows of Cleaned Crops Data ---")
crops_clean_df.select("year", "state", "county", "crop", "yield", "unit", "yield_lb_acre").show(10, truncate=False)

crops_clean_df.write.mode("overwrite").parquet(crops_clean_parquet_path)

