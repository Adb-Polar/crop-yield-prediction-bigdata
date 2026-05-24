#!/usr/bin/env python3
"""
Model Evaluation Utility - Crop Yield Prediction
Loads both saved models and evaluates their accuracy on the test set.
Displays regression metrics comparison and predictions sample.
"""

import sys
import os
import json
from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressionModel, LinearRegressionModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import functions as F


def load_dynamic_model(path, spark):
    metadata_path = os.path.join(path, "metadata")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata directory not found in {path}")
        
    part_files = [f for f in os.listdir(metadata_path) if f.startswith("part-")]
    if not part_files:
        raise FileNotFoundError(f"No metadata part file found in {metadata_path}")
        
    metadata_file = os.path.join(metadata_path, part_files[0])
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
        
    model_class = metadata.get("class", "")
    if "LinearRegressionModel" in model_class:
        return LinearRegressionModel.load(path)
    elif "RandomForestRegressionModel" in model_class:
        return RandomForestRegressionModel.load(path)
    else:
        raise ValueError(f"Unsupported model class '{model_class}' at {path}")


def main():
    # Initialize Spark Session optimized for memory usage
    spark = (
        SparkSession.builder.appName("CropYieldModelEvaluation")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    lr_model_path = "models/linear_regression_model"
    rf_model_path = "models/random_forest_model"
    tuned_lr_model_path = "models/best_tuned_linear_regression"
    tuned_rf_model_path = "models/best_tuned_random_forest"
    best_tuned_model_path = "models/best_tuned_model"

    print("Loading test dataset...")
    if not os.path.exists(ml_ready_path):
        print(
            f"Error: ML-ready dataset not found at {ml_ready_path}.", file=sys.stderr
        )
        spark.stop()
        sys.exit(1)

    if not os.path.exists(lr_model_path) or not os.path.exists(rf_model_path):
        print(
            f"Error: Saved baseline models not found under models/ directory.",
            file=sys.stderr,
        )
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(ml_ready_path)

    # Perform the exact same train/test split (70-30, seed 42)
    print("Extracting testing split (30%)...")
    _, test_df = df.randomSplit([0.7, 0.3], seed=400222)
    test_count = test_df.count()
    print(f"Loaded {test_count:,} test records.")

    # Load baseline models
    print("Loading baseline Linear Regression model...")
    try:
        lr_model = LinearRegressionModel.load(lr_model_path)
        print("  - Successfully loaded: Linear Regression Model")
    except Exception as e:
        print(f"Error loading Linear Regression model: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("Loading baseline Random Forest model...")
    try:
        rf_model = RandomForestRegressionModel.load(rf_model_path)
        print("  - Successfully loaded: Random Forest Regressor Model")
    except Exception as e:
        print(f"Error loading Random Forest model: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Load tuned models
    tuned_lr_model = None
    if os.path.exists(tuned_lr_model_path):
        print("Loading Best Tuned Linear Regression model...")
        try:
            tuned_lr_model = LinearRegressionModel.load(tuned_lr_model_path)
            print("  - Successfully loaded: Best Tuned LR Model")
        except Exception as e:
            print(f"Warning: Failed to load tuned LR model: {e}", file=sys.stderr)

    tuned_rf_model = None
    if os.path.exists(tuned_rf_model_path):
        print("Loading Best Tuned Random Forest model...")
        try:
            tuned_rf_model = RandomForestRegressionModel.load(tuned_rf_model_path)
            print("  - Successfully loaded: Best Tuned RF Model")
        except Exception as e:
            print(f"Warning: Failed to load tuned RF model: {e}", file=sys.stderr)

    best_tuned_model = None
    if os.path.exists(best_tuned_model_path):
        print("Loading Best Tuned overall model...")
        try:
            best_tuned_model = load_dynamic_model(best_tuned_model_path, spark)
            print("  - Successfully loaded: Best Tuned Overall Model")
        except Exception as e:
            print(f"Warning: Failed to load best tuned model: {e}", file=sys.stderr)

    # Run predictions
    print("Running predictions on test set...")
    lr_predictions = lr_model.transform(test_df)
    rf_predictions = rf_model.transform(test_df)
    
    tuned_lr_predictions = tuned_lr_model.transform(test_df) if tuned_lr_model else None
    tuned_rf_predictions = tuned_rf_model.transform(test_df) if tuned_rf_model else None
    best_predictions = best_tuned_model.transform(test_df) if best_tuned_model else None

    # Calculate metrics
    eval_rmse = RegressionEvaluator(
        labelCol="yield_lb_acre", predictionCol="prediction", metricName="rmse"
    )
    eval_mae = RegressionEvaluator(
        labelCol="yield_lb_acre", predictionCol="prediction", metricName="mae"
    )
    eval_r2 = RegressionEvaluator(
        labelCol="yield_lb_acre", predictionCol="prediction", metricName="r2"
    )

    lr_rmse = eval_rmse.evaluate(lr_predictions)
    lr_mae = eval_mae.evaluate(lr_predictions)
    lr_r2 = eval_r2.evaluate(lr_predictions)

    rf_rmse = eval_rmse.evaluate(rf_predictions)
    rf_mae = eval_mae.evaluate(rf_predictions)
    rf_r2 = eval_r2.evaluate(rf_predictions)

    tuned_lr_rmse = eval_rmse.evaluate(tuned_lr_predictions) if tuned_lr_predictions else None
    tuned_lr_mae = eval_mae.evaluate(tuned_lr_predictions) if tuned_lr_predictions else None
    tuned_lr_r2 = eval_r2.evaluate(tuned_lr_predictions) if tuned_lr_predictions else None

    tuned_rf_rmse = eval_rmse.evaluate(tuned_rf_predictions) if tuned_rf_predictions else None
    tuned_rf_mae = eval_mae.evaluate(tuned_rf_predictions) if tuned_rf_predictions else None
    tuned_rf_r2 = eval_r2.evaluate(tuned_rf_predictions) if tuned_rf_predictions else None

    best_rmse = eval_rmse.evaluate(best_predictions) if best_predictions else None
    best_mae = eval_mae.evaluate(best_predictions) if best_predictions else None
    best_r2 = eval_r2.evaluate(best_predictions) if best_predictions else None

    # Print comparison table
    print("\n" + "=" * 125)
    print(" MODEL ACCURACY METRICS COMPARISON")
    print("=" * 125)
    
    headers = [f"{'Metric':<22}", f"{'LR (Baseline)':<18}", f"{'RF (Baseline)':<18}"]
    if tuned_lr_model:
        headers.append(f"{'LR (Tuned)':<18}")
    if tuned_rf_model:
        headers.append(f"{'RF (Tuned)':<18}")
    if best_tuned_model:
        headers.append(f"{'Best Overall':<18}")
        
    border_len = 22 + 18 * (len(headers) - 1) + 3 * (len(headers) - 1)
    print(" | ".join(headers))
    print("-" * border_len)
    
    # R2
    row_r2 = [f"{'R-squared (R²)':<22}", f"{lr_r2:<18.4f}", f"{rf_r2:<18.4f}"]
    if tuned_lr_model:
        row_r2.append(f"{tuned_lr_r2:<18.4f}")
    if tuned_rf_model:
        row_r2.append(f"{tuned_rf_r2:<18.4f}")
    if best_tuned_model:
        row_r2.append(f"{best_r2:<18.4f}")
    print(" | ".join(row_r2))
    
    # RMSE
    row_rmse = [f"{'RMSE (lbs/acre)':<22}", f"{lr_rmse:<18.2f}", f"{rf_rmse:<18.2f}"]
    if tuned_lr_model:
        row_rmse.append(f"{tuned_lr_rmse:<18.2f}")
    if tuned_rf_model:
        row_rmse.append(f"{tuned_rf_rmse:<18.2f}")
    if best_tuned_model:
        row_rmse.append(f"{best_rmse:<18.2f}")
    print(" | ".join(row_rmse))
    
    # MAE
    row_mae = [f"{'MAE (lbs/acre)':<22}", f"{lr_mae:<18.2f}", f"{rf_mae:<18.2f}"]
    if tuned_lr_model:
        row_mae.append(f"{tuned_lr_mae:<18.2f}")
    if tuned_rf_model:
        row_mae.append(f"{tuned_rf_mae:<18.2f}")
    if best_tuned_model:
        row_mae.append(f"{best_mae:<18.2f}")
    print(" | ".join(row_mae))
    
    print("=" * border_len)

    # Display actual vs. predicted sample for Linear Regression
    print("\nSample Predictions: Linear Regression (Actual vs. Predicted):")
    lr_sample_df = (
        lr_predictions.select("year", "state", "crop", "yield_lb_acre", "prediction")
        .withColumn("error", F.col("prediction") - F.col("yield_lb_acre"))
        .withColumn(
            "abs_error_pct",
            F.when(F.col("yield_lb_acre") == 0.0, 0.0).otherwise(
                F.abs(F.col("error")) / F.col("yield_lb_acre") * 100
            ),
        )
    )
    lr_sample_df.show(10, truncate=False)

    # Display actual vs. predicted sample for Random Forest
    print("\nSample Predictions: Random Forest (Actual vs. Predicted):")
    rf_sample_df = (
        rf_predictions.select("year", "state", "crop", "yield_lb_acre", "prediction")
        .withColumn("error", F.col("prediction") - F.col("yield_lb_acre"))
        .withColumn(
            "abs_error_pct",
            F.when(F.col("yield_lb_acre") == 0.0, 0.0).otherwise(
                F.abs(F.col("error")) / F.col("yield_lb_acre") * 100
            ),
        )
    )
    rf_sample_df.show(10, truncate=False)

    # Display actual vs. predicted sample for Tuned LR
    if tuned_lr_predictions:
        print("\nSample Predictions: Tuned Linear Regression (Actual vs. Predicted):")
        tuned_lr_sample_df = (
            tuned_lr_predictions.select("year", "state", "crop", "yield_lb_acre", "prediction")
            .withColumn("error", F.col("prediction") - F.col("yield_lb_acre"))
            .withColumn(
                "abs_error_pct",
                F.when(F.col("yield_lb_acre") == 0.0, 0.0).otherwise(
                    F.abs(F.col("error")) / F.col("yield_lb_acre") * 100
                ),
            )
        )
        tuned_lr_sample_df.show(10, truncate=False)

    # Display actual vs. predicted sample for Tuned RF
    if tuned_rf_predictions:
        print("\nSample Predictions: Tuned Random Forest (Actual vs. Predicted):")
        tuned_rf_sample_df = (
            tuned_rf_predictions.select("year", "state", "crop", "yield_lb_acre", "prediction")
            .withColumn("error", F.col("prediction") - F.col("yield_lb_acre"))
            .withColumn(
                "abs_error_pct",
                F.when(F.col("yield_lb_acre") == 0.0, 0.0).otherwise(
                    F.abs(F.col("error")) / F.col("yield_lb_acre") * 100
                ),
            )
        )
        tuned_rf_sample_df.show(10, truncate=False)

    # Display actual vs. predicted sample for Best Tuned Model
    if best_predictions:
        print("\nSample Predictions: Best Tuned Overall Model (Actual vs. Predicted):")
        best_sample_df = (
            best_predictions.select("year", "state", "crop", "yield_lb_acre", "prediction")
            .withColumn("error", F.col("prediction") - F.col("yield_lb_acre"))
            .withColumn(
                "abs_error_pct",
                F.when(F.col("yield_lb_acre") == 0.0, 0.0).otherwise(
                    F.abs(F.col("error")) / F.col("yield_lb_acre") * 100
                ),
            )
        )
        best_sample_df.show(10, truncate=False)

    # Display top 5 largest residuals for all
    print("\nTop 5 Largest Residuals (Linear Regression Baseline):")
    lr_sample_df.orderBy(F.desc("abs_error_pct")).show(5, truncate=False)

    print("\nTop 5 Largest Residuals (Random Forest Baseline):")
    rf_sample_df.orderBy(F.desc("abs_error_pct")).show(5, truncate=False)

    if tuned_lr_predictions:
        print("\nTop 5 Largest Residuals (Tuned Linear Regression):")
        tuned_lr_sample_df.orderBy(F.desc("abs_error_pct")).show(5, truncate=False)

    if tuned_rf_predictions:
        print("\nTop 5 Largest Residuals (Tuned Random Forest):")
        tuned_rf_sample_df.orderBy(F.desc("abs_error_pct")).show(5, truncate=False)

    if best_predictions:
        print("\nTop 5 Largest Residuals (Best Tuned Overall Model):")
        best_sample_df.orderBy(F.desc("abs_error_pct")).show(5, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
