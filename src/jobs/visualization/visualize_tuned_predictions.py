#!/usr/bin/env python3
"""
Tuned Model Predictions Visualization - Crop Yield Prediction
Loads both saved tuned models, runs predictions on the test set, and generates
visualizations (Actual vs. Predicted, Residuals Distribution, and MAE by Crop).
"""

import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressionModel, LinearRegressionModel
from pyspark.sql import functions as F

def main():
    # Initialize Spark Session optimized for memory usage
    spark = (
        SparkSession.builder.appName("VisualizeTunedModelPredictions")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    lr_model_path = "models/best_tuned_linear_regression"
    rf_model_path = "models/best_tuned_random_forest"
    output_img_path = "eda/tuned_model_predictions_visualization.png"

    os.makedirs("eda", exist_ok=True)

    print("Loading test dataset...")
    if not os.path.exists(ml_ready_path):
        print(f"❌ Error: ML-ready dataset not found at {ml_ready_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    if not os.path.exists(lr_model_path) or not os.path.exists(rf_model_path):
        print(f"❌ Error: Saved tuned models not found under models/.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(ml_ready_path)
    
    # Perform the exact same train/test split (80-20, seed 42)
    print("Extracting testing split (20%)...")
    _, test_df = df.randomSplit([0.8, 0.2], seed=42)

    # Load models
    print("Loading tuned models...")
    try:
        lr_model = LinearRegressionModel.load(lr_model_path)
        rf_model = RandomForestRegressionModel.load(rf_model_path)
    except Exception as e:
        print(f"❌ Error loading models: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    # Run predictions
    print("Running predictions...")
    lr_preds = lr_model.transform(test_df).select("crop", "yield_lb_acre", F.col("prediction").alias("pred_lr"))
    rf_preds = rf_model.transform(test_df).select("crop", "yield_lb_acre", F.col("prediction").alias("pred_rf"))

    # Sample predictions for plotting to fit driver memory safely
    sample_limit = 5000
    lr_count = lr_preds.count()
    fraction = min(1.0, float(sample_limit) / lr_count)
    
    print("Sampling predictions for plotting...")
    lr_sample_pd = lr_preds.sample(False, fraction, seed=42).toPandas()
    rf_sample_pd = rf_preds.sample(False, fraction, seed=42).toPandas()

    # Calculate residuals (errors)
    lr_sample_pd["residual_lr"] = lr_sample_pd["pred_lr"] - lr_sample_pd["yield_lb_acre"]
    rf_sample_pd["residual_rf"] = rf_sample_pd["pred_rf"] - rf_sample_pd["yield_lb_acre"]

    # Calculate MAE by crop in Spark for accuracy
    print("Calculating average prediction error (MAE) by crop...")
    lr_mae_by_crop = lr_preds.withColumn("ae", F.abs(F.col("pred_lr") - F.col("yield_lb_acre"))) \
        .groupBy("crop").agg(F.avg("ae").alias("mae_lr"), F.count("*").alias("count"))
        
    rf_mae_by_crop = rf_preds.withColumn("ae", F.abs(F.col("pred_rf") - F.col("yield_lb_acre"))) \
        .groupBy("crop").agg(F.avg("ae").alias("mae_rf"))

    # Join and get top 8 crops by record count
    mae_comparison_pd = lr_mae_by_crop.join(rf_mae_by_crop, on="crop", how="inner") \
        .orderBy(F.desc("count")).limit(8).toPandas()

    # Apply modern visualization settings
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Plot 1: Tuned Linear Regression Actual vs. Predicted
    ax1 = axes[0, 0]
    sns.scatterplot(
        data=lr_sample_pd,
        x="yield_lb_acre",
        y="pred_lr",
        alpha=0.4,
        color="#2980B9",
        s=15,
        ax=ax1
    )
    # 45-degree reference line
    min_val = min(lr_sample_pd["yield_lb_acre"].min(), lr_sample_pd["pred_lr"].min())
    max_val = max(lr_sample_pd["yield_lb_acre"].max(), lr_sample_pd["pred_lr"].max())
    ax1.plot([min_val, max_val], [min_val, max_val], color="#E74C3C", linestyle="--", linewidth=2, label="Perfect Fit (y=x)")
    ax1.set_title("Tuned Linear Regression: Actual vs. Predicted Yield", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Actual Yield (lbs/acre)", fontsize=11)
    ax1.set_ylabel("Predicted Yield (lbs/acre)", fontsize=11)
    ax1.legend()

    # Plot 2: Tuned Random Forest Actual vs. Predicted
    ax2 = axes[0, 1]
    sns.scatterplot(
        data=rf_sample_pd,
        x="yield_lb_acre",
        y="pred_rf",
        alpha=0.4,
        color="#27AE60",
        s=15,
        ax=ax2
    )
    # 45-degree reference line
    min_val_rf = min(rf_sample_pd["yield_lb_acre"].min(), rf_sample_pd["pred_rf"].min())
    max_val_rf = max(rf_sample_pd["yield_lb_acre"].max(), rf_sample_pd["pred_rf"].max())
    ax2.plot([min_val_rf, max_val_rf], [min_val_rf, max_val_rf], color="#E74C3C", linestyle="--", linewidth=2, label="Perfect Fit (y=x)")
    ax2.set_title("Tuned Random Forest: Actual vs. Predicted Yield", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Actual Yield (lbs/acre)", fontsize=11)
    ax2.set_ylabel("Predicted Yield (lbs/acre)", fontsize=11)
    ax2.legend()

    # Plot 3: Residuals Distribution Comparison (Errors)
    ax3 = axes[1, 0]
    sns.kdeplot(data=lr_sample_pd["residual_lr"], color="#2980B9", fill=True, alpha=0.3, label="Tuned Linear Regression", ax=ax3)
    sns.kdeplot(data=rf_sample_pd["residual_rf"], color="#27AE60", fill=True, alpha=0.3, label="Tuned Random Forest", ax=ax3)
    ax3.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax3.set_xlim(-8000, 8000) # Zoom in to see the peak
    ax3.set_title("Residuals (Prediction Errors) Distribution", fontsize=13, fontweight="bold", pad=10)
    ax3.set_xlabel("Residual (Predicted - Actual in lbs/acre)", fontsize=11)
    ax3.set_ylabel("Density", fontsize=11)
    ax3.legend()

    # Plot 4: Prediction Error (MAE) by Crop for Top 8 Crops
    ax4 = axes[1, 1]
    # Melt comparison df for Seaborn barplot
    melted_mae = pd.melt(
        mae_comparison_pd,
        id_vars=["crop"],
        value_vars=["mae_lr", "mae_rf"],
        var_name="Model",
        value_name="MAE"
    )
    melted_mae["Model"] = melted_mae["Model"].map({"mae_lr": "Tuned Linear Regression", "mae_rf": "Tuned Random Forest"})
    
    sns.barplot(
        data=melted_mae,
        x="crop",
        y="MAE",
        hue="Model",
        palette={"Tuned Linear Regression": "#2980B9", "Tuned Random Forest": "#27AE60"},
        ax=ax4
    )
    ax4.set_title("Mean Absolute Error (MAE) by Crop Type (Top 8 Crops)", fontsize=13, fontweight="bold", pad=10)
    ax4.set_xlabel("Crop Type", fontsize=11)
    ax4.set_ylabel("MAE (lbs/acre)", fontsize=11)
    ax4.tick_params(axis='x', rotation=30)
    ax4.legend(title="Model Type")

    # Global title and adjustments
    plt.suptitle("Crop Yield Prediction: Tuned Model Predictions & Residual Analysis", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    print(f"Saving final chart to {output_img_path}...")
    plt.savefig(output_img_path, dpi=200)
    plt.close()
    print("Tuned predictions visualization chart saved successfully!")

    spark.stop()

if __name__ == "__main__":
    main()
