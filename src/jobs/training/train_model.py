#!/usr/bin/env python3
"""
Model Training Pipeline - Crop Yield Prediction
Trains and evaluates Linear Regression and Random Forest Regressor models on Spark ML features.
Saves the best model based on R-squared performance on the test set.
"""

import sys
import os
from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

def main():
    # Initialize Spark Session optimized for memory usage (12GB RAM, i3 processor limit)
    spark = (
        SparkSession.builder.appName("CropYieldModelTraining")
        .config("spark.driver.memory", "6g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .master("local[3]")
        .getOrCreate()
    )

    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    models_dir = "models"
    summary_path = "models/model_training_summary.md"

    os.makedirs(models_dir, exist_ok=True)

    print("Loading preprocessed ML-ready dataset...")
    if not os.path.exists(ml_ready_path):
        print(f"Error: ML-ready dataset not found at {ml_ready_path}. Run preprocess_data.py or main.py first.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    df = spark.read.parquet(ml_ready_path)
    total_count = df.count()
    print(f"Loaded dataset containing {total_count:,} records.")

    print("Splitting dataset into training (70%) and testing (30%)...")
    train_df, test_df = df.randomSplit([0.7, 0.3], seed=42)
    train_count = train_df.count()
    test_count = test_df.count()
    print(f"  - Training records: {train_count:,}")
    print(f"  - Testing records: {test_count:,}")

    # Initialize evaluators
    eval_rmse = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="rmse")
    eval_mae = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="mae")
    eval_r2 = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="r2")

    # ==========================================
    # 1. Model 1: Baseline Linear Regression
    # ==========================================
    print("\n--- 1. Training Baseline Linear Regression Model ---")
    lr = LinearRegression(
        featuresCol="features",
        labelCol="yield_lb_acre",
        predictionCol="prediction"
    )
    lr_model = lr.fit(train_df)
    print("Linear Regression model training complete.")

    print("Evaluating Linear Regression model on test dataset...")
    lr_predictions = lr_model.transform(test_df)
    lr_rmse = eval_rmse.evaluate(lr_predictions)
    lr_mae = eval_mae.evaluate(lr_predictions)
    lr_r2 = eval_r2.evaluate(lr_predictions)
    print(f"  - LR RMSE: {lr_rmse:.2f} lbs/acre")
    print(f"  - LR MAE:  {lr_mae:.2f} lbs/acre")
    print(f"  - LR R²:   {lr_r2:.4f}")

    # ==========================================
    # 2. Model 2: Random Forest Regressor
    # ==========================================
    print("\n--- 2. Training Random Forest Regressor ---")
    # maxDepth and numTrees are set conservatively to prevent out-of-memory on 12GB RAM system
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="yield_lb_acre",
        predictionCol="prediction",
        numTrees=25,
        maxDepth=6,
        maxBins=1100,
        seed=42
    )
    rf_model = rf.fit(train_df)
    print("Random Forest model training complete.")

    print("Evaluating Random Forest model on test dataset...")
    rf_predictions = rf_model.transform(test_df)
    rf_rmse = eval_rmse.evaluate(rf_predictions)
    rf_mae = eval_mae.evaluate(rf_predictions)
    rf_r2 = eval_r2.evaluate(rf_predictions)
    print(f"  - RF RMSE: {rf_rmse:.2f} lbs/acre")
    print(f"  - RF MAE:  {rf_mae:.2f} lbs/acre")
    print(f"  - RF R²:   {rf_r2:.4f}")

    # ==========================================
    # 3. Model Serialization (Save Both Models)
    # ==========================================
    lr_model_path = os.path.join(models_dir, "linear_regression_model")
    rf_model_path = os.path.join(models_dir, "random_forest_model")

    print(f"\nSaving Linear Regression model to: {lr_model_path}")
    lr_model.write().overwrite().save(lr_model_path)

    print(f"Saving Random Forest Regressor model to: {rf_model_path}")
    rf_model.write().overwrite().save(rf_model_path)
    print("Both models saved successfully!")

    # Write Model Training Summary Report
    print(f"\nWriting training summary to: {summary_path}")
    with open(summary_path, "w") as f:
        f.write("# Crop Yield Prediction: Model Training & Evaluation Summary\n\n")
        f.write("This report summarizes the performance of the trained crop yield prediction models on the preprocessed ML-ready dataset.\n\n")
        
        f.write("## Dataset Characteristics\n")
        f.write(f"- **Total Records:** {total_count:,}\n")
        f.write(f"- **Training Set Size (70%):** {train_count:,} records\n")
        f.write(f"- **Testing Set Size (30%):** {test_count:,} records\n\n")
        
        f.write("## Model Performance Comparison\n")
        f.write("| Model | Root Mean Squared Error (RMSE) | Mean Absolute Error (MAE) | R-squared ($R^2$) | Saved Path |\n")
        f.write("| :--- | :---: | :---: | :---: | :--- |\n")
        f.write(f"| **Linear Regression (Baseline)** | {lr_rmse:.2f} lbs/acre | {lr_mae:.2f} lbs/acre | {lr_r2:.4f} | `{lr_model_path}/` |\n")
        f.write(f"| **Random Forest Regressor** | {rf_rmse:.2f} lbs/acre | {rf_mae:.2f} lbs/acre | {rf_r2:.4f} | `{rf_model_path}/` |\n\n")
        
        f.write("## Model Configurations\n")
        f.write("### Random Forest Configuration:\n")
        f.write("- **Number of Trees:** 25\n")
        f.write("- **Max Tree Depth:** 6\n")
        f.write("- **Max Bins:** 1100\n")
        f.write("- **Random Seed:** 42\n\n")
            
        f.write("## Next Steps\n")
        f.write("1. **Feature Importances:** Extract and plot feature importances from the Random Forest model to understand the most critical yield predictors.\n")
        f.write("2. **Hyperparameter Tuning:** Run a CrossValidator or ParamGridBuilder to optimize the number of trees and tree depths.\n")
        f.write("3. **Deployment:** Create a serving script to run inference on new county-level weather and soil data.\n\n")
        
        f.write("*Report generated automatically by `train_model.py` on 2026-05-23.*\n")

    print("\nModel Training Pipeline successfully completed!")
    spark.stop()

if __name__ == "__main__":
    main()
