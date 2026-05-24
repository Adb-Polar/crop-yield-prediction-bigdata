#!/usr/bin/env python3
"""
Preprocessing Pipeline - Machine Learning Ready Dataset Generation

Applies categorical encoding, feature scaling, high-cardinality handling,
and missing soil imputation to produce a clean, ML-ready dataset in Parquet format.
"""

import sys
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml import Pipeline

def main():
    # Configure Spark Session optimized for memory usage (12GB RAM, i3 limit)
    spark = (
        SparkSession.builder.appName("PreprocessData")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    output_path = "cleaned_data/ml_ready_dataset_parquet"

    print("Loading master modeling dataset...")
    if not os.path.exists(master_modeling_path):
        print(f"❌ Error: Master dataset not found at {master_modeling_path}. Run main.py first.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(master_modeling_path)
    print(f"Loaded master dataset containing {df.count()} records.")

    # ==========================================
    # 1. Soil Imputation (Minor Soil Nulls)
    # ==========================================
    print("Step 1: Calculating median values for soil attributes...")
    # Calculate median of avg_soil_quality and avg_drainage_score
    soil_stats = df.select(
        F.percentile_approx("avg_soil_quality", 0.5).alias("median_soil_quality"),
        F.percentile_approx("avg_drainage_score", 0.5).alias("median_drainage_score")
    ).collect()[0]

    median_soil_quality = soil_stats["median_soil_quality"] or 50.0
    median_drainage_score = soil_stats["median_drainage_score"] or 0.0

    print(f"   - Median Soil Quality: {median_soil_quality:.2f}")
    print(f"   - Median Drainage Score: {median_drainage_score:.2f}")

    # Impute missing soil values
    df_imputed = df.na.fill({
        "avg_soil_quality": median_soil_quality,
        "avg_drainage_score": median_drainage_score,
        "dominant_soil": "Unknown"
    })

    # Impute missing monthly weather values using annual fallbacks
    print("Step 1.5: Imputing missing monthly weather columns...")
    for m in range(1, 13):
        m_str = f"{m:02d}"
        df_imputed = df_imputed.withColumn(
            f"tavg_{m_str}",
            F.coalesce(F.col(f"tavg_{m_str}"), F.col("avg_tavg"), F.lit(15.0))
        ).withColumn(
            f"prcp_{m_str}",
            F.coalesce(F.col(f"prcp_{m_str}"), F.col("total_prcp") / 12.0, F.lit(0.0))
        )

    # ==========================================
    # 2. High-Cardinality / Categorical Setup
    # ==========================================
    print("Step 2: Preparing categorical columns...")

    # We will build a pipeline for label indexing and one-hot encoding:
    # 1. StringIndexer converts strings (crop, state, dominant_soil) to index values.
    # 2. OneHotEncoder converts low cardinality indexes to sparse vectors.

    indexer_crop = StringIndexer(inputCol="crop", outputCol="crop_index", handleInvalid="keep")
    indexer_state = StringIndexer(inputCol="state", outputCol="state_index", handleInvalid="keep")
    indexer_soil = StringIndexer(inputCol="dominant_soil", outputCol="soil_index", handleInvalid="keep")

    ohe_crop = OneHotEncoder(inputCol="crop_index", outputCol="crop_vector")
    ohe_state = OneHotEncoder(inputCol="state_index", outputCol="state_vector")

    # ==========================================
    # 3. Vector Assembly & Feature Scaling
    # ==========================================
    print("Step 3: Assembling features and configuring standard scaler...")

    # Numeric features to scale, including new monthly weather features
    monthly_cols = []
    for m in range(1, 13):
        monthly_cols.append(f"tavg_{m:02d}")
        monthly_cols.append(f"prcp_{m:02d}")

    numeric_cols = [
        "avg_soil_quality",
        "avg_drainage_score",
        "avg_tmax",
        "avg_tmin",
        "avg_tavg",
        "total_prcp"
    ] + monthly_cols

    # Vector assembler for numeric columns
    assembler_numeric = VectorAssembler(
        inputCols=numeric_cols,
        outputCol="numeric_features"
    )

    # Standard scaler scales numeric columns to mean=0, std=1
    scaler = StandardScaler(
        inputCol="numeric_features",
        outputCol="scaled_numeric_features",
        withStd=True,
        withMean=True
    )

    # Final Vector Assembler: combines all features (scaled numerics + encoded categoricals)
    # into a single vector column that PySpark ML can directly use.
    assembler_final = VectorAssembler(
        inputCols=["scaled_numeric_features", "crop_vector", "state_vector", "soil_index"],
        outputCol="features"
    )

    # Build and run the Pipeline
    pipeline = Pipeline(stages=[
        indexer_crop,
        indexer_state,
        indexer_soil,
        ohe_crop,
        ohe_state,
        assembler_numeric,
        scaler,
        assembler_final
    ])

    print("Running pipeline transformations...")
    pipeline_model = pipeline.fit(df_imputed)
    df_preprocessed = pipeline_model.transform(df_imputed)

    # ==========================================
    # 4. Final Output Dataset Selection
    # ==========================================
    print("Step 4: Selecting and writing preprocessed columns...")

    # Keep identifier columns, raw columns, intermediate encoded columns, and the final feature vector.
    # High-cardinality features 'county' is dropped, but we keep 'FIPS' and 'year' as record trackers.
    final_cols = [
        "year",
        "FIPS",
        "crop",
        "state",
        "yield_lb_acre",            # Target variable
        "avg_soil_quality",         # Imputed raw features
        "avg_drainage_score",
        "avg_tmax",                 # Cleaned weather features
        "avg_tmin",
        "avg_tavg",
        "total_prcp",
        *monthly_cols,              # Add all 24 monthly weather features to output
        "crop_index",               # Label encoded representations
        "state_index",
        "soil_index",
        "features"                  # Final assembled ML feature vector
    ]

    df_output = df_preprocessed.select(final_cols)

    print(f"Writing preprocessed dataset to: {output_path} ...")
    df_output.write.mode("overwrite").parquet(output_path)
    df_output.show(20, False)

    print("\n🎉 ML Preprocessing Pipeline successfully executed!")
    print("ML-Ready Dataset Schema:")
    df_output.printSchema()

    print("\nFirst 5 rows preview:")
    df_output.show(5, truncate=True)

    spark.stop()

if __name__ == "__main__":
    main()
