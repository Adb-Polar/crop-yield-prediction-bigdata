#!/usr/bin/env python3
"""
Utility Script - Show All Cleaned Datasets

Loads and displays previews (counts, schemas, and sample rows) of all individual
cleaned datasets as well as the final merged master modeling dataset.
"""

import os
import sys
from pyspark.sql import SparkSession

def show_dataset_preview(spark, path, name, rows=20):
    print(f"\n" + "=" * 80)
    print(f" PREVIEW: {name.upper()}")
    print(f" Path: {path}")
    print("=" * 80)
    
    if not os.path.exists(path):
        print(f"⚠️  Warning: Dataset does not exist yet. Run main.py to generate it.\n")
        return
        
    try:
        df = spark.read.parquet(path)
        count = df.count()
        print(f"Total Record Count: {count}")
        print("\nSchema:")
        df.printSchema()
        print(f"\nFirst {rows} Rows:")
        df.show(rows, truncate=False)
    except Exception as e:
        print(f"❌ Error loading dataset: {e}\n", file=sys.stderr)

def main():
    # Configure Spark Session optimized for memory usage
    spark = (
        SparkSession.builder.appName("ShowAllCleanedData")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    ROWS = 20

    datasets = [
        ("Cleaned Crops Dataset", "cleaned_data/crops_clean_parquet"),
        ("Cleaned Soil Dataset (with FIPS mapping)", "cleaned_data/soil_with_fips_parquet"),
        ("Cleaned Weather Dataset (with Fallback Imputation)", "cleaned_data/weather_county_imputed_parquet"),
        ("Final Master Modeling Dataset", "cleaned_data/master_modeling_dataset_parquet"),
        ("Preprocessed ML-Ready Dataset", "cleaned_data/ml_ready_dataset_parquet"),
    ]

    for name, path in datasets:
        show_dataset_preview(spark, path, name, ROWS)

    spark.stop()

if __name__ == "__main__":
    main()
