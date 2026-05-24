#!/usr/bin/env python3
"""
Simplified Model Evaluation Utility - Crop Yield Prediction
Loads saved models and evaluates their accuracy on the test set.
Displays regression metrics comparison and 5-row predictions sample (no error/abs_error_pct).
"""

import sys
import os
from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressionModel, LinearRegressionModel
from pyspark.ml.evaluation import RegressionEvaluator

def main():
    # Initialize Spark Session optimized for memory usage (6GB memory, 2 cores)
    spark = (
        SparkSession.builder.appName("CropYieldModelEvaluationSimplified")
        .config("spark.driver.memory", "6g")
        .config("spark.executor.memory", "6g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    # Suppress verbose Spark logging
    spark.sparkContext.setLogLevel("WARN")

    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    lr_model_path = "models/linear_regression_model"
    tuned_lr_model_path = "models/best_tuned_linear_regression"
    rf_model_path = "models/random_forest_model"
    tuned_rf_model_path = "models/best_tuned_random_forest"

    print("Loading test dataset...")
    if not os.path.exists(ml_ready_path):
        print(f"Error: ML-ready dataset not found at {ml_ready_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(ml_ready_path)

    # Perform the exact same train/test split (70-30, seed 400222 as in evaluate_saved_model.py)
    print("Extracting testing split (30%)...")
    _, test_df = df.randomSplit([0.7, 0.3], seed=400222)
    test_count = test_df.count()
    print(f"Loaded {test_count:,} test records.")

    # Load baseline and tuned models
    models = {}
    model_paths = {
        "LR (Baseline)": (LinearRegressionModel, lr_model_path),
        "LR (Tuned)": (LinearRegressionModel, tuned_lr_model_path),
        "RF (Baseline)": (RandomForestRegressionModel, rf_model_path),
        "RF (Tuned)": (RandomForestRegressionModel, tuned_rf_model_path)
    }

    for name, (model_class, path) in model_paths.items():
        if os.path.exists(path):
            print(f"Loading {name} model...")
            try:
                models[name] = model_class.load(path)
                print(f"  - Successfully loaded: {name}")
            except Exception as e:
                print(f"Error loading {name} model from {path}: {e}", file=sys.stderr)
        else:
            print(f"Warning: {name} model not found at {path}")

    if not models:
        print("Error: No models could be loaded.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Run predictions and calculate metrics
    predictions = {}
    metrics = {}

    eval_rmse = RegressionEvaluator(
        labelCol="yield_lb_acre", predictionCol="prediction", metricName="rmse"
    )
    eval_mae = RegressionEvaluator(
        labelCol="yield_lb_acre", predictionCol="prediction", metricName="mae"
    )
    eval_r2 = RegressionEvaluator(
        labelCol="yield_lb_acre", predictionCol="prediction", metricName="r2"
    )

    for name, model in models.items():
        print(f"Running predictions and evaluating metrics for {name}...")
        pred_df = model.transform(test_df)
        predictions[name] = pred_df
        
        # Evaluate metrics
        rmse = eval_rmse.evaluate(pred_df)
        mae = eval_mae.evaluate(pred_df)
        r2 = eval_r2.evaluate(pred_df)
        metrics[name] = {"r2": r2, "rmse": rmse, "mae": mae}

    # Print comparison table
    print("\n" + "=" * 100)
    print(" MODEL ACCURACY METRICS COMPARISON")
    print("=" * 100)
    
    headers = [f"{'Metric':<22}"]
    for name in model_paths.keys():
        if name in metrics:
            headers.append(f"{name:<18}")
            
    print(" | ".join(headers))
    border_len = len(" | ".join(headers))
    print("-" * border_len)
    
    # R2 Row
    row_r2 = [f"{'R-squared (R²)':<22}"]
    for name in model_paths.keys():
        if name in metrics:
            row_r2.append(f"{metrics[name]['r2']:<18.4f}")
    print(" | ".join(row_r2))
    
    # RMSE Row
    row_rmse = [f"{'RMSE (lbs/acre)':<22}"]
    for name in model_paths.keys():
        if name in metrics:
            row_rmse.append(f"{metrics[name]['rmse']:<18.2f}")
    print(" | ".join(row_rmse))
    
    # MAE Row
    row_mae = [f"{'MAE (lbs/acre)':<22}"]
    for name in model_paths.keys():
        if name in metrics:
            row_mae.append(f"{metrics[name]['mae']:<18.2f}")
    print(" | ".join(row_mae))
    
    print("=" * border_len)

    # Display prediction samples (5 rows) for each model
    order = ["LR (Baseline)", "LR (Tuned)", "RF (Baseline)", "RF (Tuned)"]
    for name in order:
        if name in predictions:
            # Convert internal name to user-friendly label matching the prompt
            if name == "LR (Baseline)":
                display_name = "Linear Regression"
            elif name == "LR (Tuned)":
                display_name = "Fine Tuned Linear Regression"
            elif name == "RF (Baseline)":
                display_name = "Random Forest"
            elif name == "RF (Tuned)":
                display_name = "Tuned Random Forest"
            else:
                display_name = name
                
            print(f"\n5 Rows of {display_name} Prediction Sample:")
            sample_df = predictions[name].select("year", "state", "crop", "yield_lb_acre", "prediction")
            sample_df.show(5, truncate=False)

    spark.stop()

if __name__ == "__main__":
    main()
