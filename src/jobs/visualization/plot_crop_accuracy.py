#!/usr/bin/env python3
"""
Crop Prediction Accuracy Visualization - Crop Yield Prediction
Computes R-squared (R2) and MAE per crop for both models on the test set,
and plots a horizontal bar chart comparing the accuracy of each crop.
"""

import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressionModel, LinearRegressionModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import functions as F

def main():
    # Initialize Spark Session optimized for memory usage
    spark = (
        SparkSession.builder.appName("PlotCropAccuracy")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    lr_model_path = "models/linear_regression_model"
    rf_model_path = "models/random_forest_model"
    output_img_path = "eda/crop_prediction_accuracy.png"

    os.makedirs("eda", exist_ok=True)

    print("Loading test dataset...")
    if not os.path.exists(ml_ready_path):
        print(f"❌ Error: ML-ready dataset not found at {ml_ready_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    if not os.path.exists(lr_model_path) or not os.path.exists(rf_model_path):
        print(f"❌ Error: Saved models not found under models/.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(ml_ready_path)
    
    # Perform the exact same train/test split (80-20, seed 42)
    print("Extracting testing split (20%)...")
    _, test_df = df.randomSplit([0.8, 0.2], seed=42)

    # Load models
    print("Loading models...")
    try:
        lr_model = LinearRegressionModel.load(lr_model_path)
        rf_model = RandomForestRegressionModel.load(rf_model_path)
    except Exception as e:
        print(f"❌ Error loading models: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Run predictions
    print("Running predictions...")
    lr_preds = lr_model.transform(test_df)
    rf_preds = rf_model.transform(test_df)

    # Get list of unique crops in test set
    crops_rows = test_df.select("crop").distinct().orderBy("crop").collect()
    crops = [row["crop"] for row in crops_rows]
    print(f"Found {len(crops)} crops to evaluate.")

    eval_r2 = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="r2")
    eval_mae = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="mae")

    accuracy_data = []

    print("Computing metrics per crop...")
    for i, crop in enumerate(crops, 1):
        crop_lr_preds = lr_preds.filter(F.col("crop") == crop)
        crop_rf_preds = rf_preds.filter(F.col("crop") == crop)
        
        count = crop_lr_preds.count()
        if count < 5:
            # Skip crops with too few test samples to get stable R2
            continue

        try:
            # R2 for Linear Regression
            lr_r2_val = eval_r2.evaluate(crop_lr_preds)
            lr_mae_val = eval_mae.evaluate(crop_lr_preds)
            
            # R2 for Random Forest
            rf_r2_val = eval_r2.evaluate(crop_rf_preds)
            rf_mae_val = eval_mae.evaluate(crop_rf_preds)

            accuracy_data.append({
                "crop": crop,
                "count": count,
                "model": "Linear Regression",
                "r2": max(0.0, lr_r2_val), # floor at 0.0 for plotting readability
                "mae": lr_mae_val
            })
            accuracy_data.append({
                "crop": crop,
                "count": count,
                "model": "Random Forest",
                "r2": max(0.0, rf_r2_val), # floor at 0.0 for plotting readability
                "mae": rf_mae_val
            })
        except Exception as e:
            print(f"  Warning: failed to compute metrics for {crop}: {e}")

    accuracy_df = pd.DataFrame(accuracy_data)
    
    # Sort crops by Linear Regression R2 score for readable plotting
    lr_ranks = accuracy_df[accuracy_df["model"] == "Linear Regression"].sort_values(by="r2", ascending=False)
    crop_order = lr_ranks["crop"].tolist()
    
    # Plotting
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 12))

    # Plot 1: R-squared (R2) Comparison
    sns.barplot(
        data=accuracy_df,
        y="crop",
        x="r2",
        hue="model",
        order=crop_order,
        palette={"Linear Regression": "#2980B9", "Random Forest": "#27AE60"},
        ax=ax1
    )
    ax1.set_title("Prediction Accuracy: R-squared ($R^2$) per Crop Type\n(Higher is Better)", fontsize=14, fontweight="bold", pad=15)
    ax1.set_xlabel("R-squared ($R^2$)", fontsize=12)
    ax1.set_ylabel("Crop Type", fontsize=12)
    ax1.set_xlim(0.0, 1.0)
    ax1.legend(title="Model Type", loc="lower right")

    # Plot 2: Mean Absolute Error (MAE) Comparison
    sns.barplot(
        data=accuracy_df,
        y="crop",
        x="mae",
        hue="model",
        order=crop_order,
        palette={"Linear Regression": "#2980B9", "Random Forest": "#27AE60"},
        ax=ax2
    )
    ax2.set_title("Prediction Error: Mean Absolute Error (MAE) per Crop Type\n(Lower is Better)", fontsize=14, fontweight="bold", pad=15)
    ax2.set_xlabel("MAE (lbs/acre)", fontsize=12)
    ax2.set_ylabel("") # Hide y-label to avoid repetition
    ax2.legend(title="Model Type", loc="lower right")

    plt.suptitle("Model Prediction Accuracy Metrics by Crop Type", fontsize=18, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    print(f"Saving final chart to {output_img_path}...")
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print("Crop prediction accuracy visualization chart saved successfully!")

    spark.stop()

if __name__ == "__main__":
    main()
