#!/usr/bin/env python3
"""
Repeated Evaluation Script - Crop Yield Prediction
Runs train-test splits repeatedly with random seeds over multiple split ratios (80-20, 50-50, 30-70)
to evaluate model performance and stability.
"""

import sys
import os
import time
import argparse
from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Run repeated evaluation with random seeds and different split ratios.")
    parser.add_argument(
        "--sample",
        type=float,
        default=1.0,
        help="Fraction of the dataset to use (0.0 to 1.0) to speed up execution and save memory. Default is 1.0 (full dataset)."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of random seed iterations per split ratio. Default is 10."
    )
    parser.add_argument(
        "--models",
        type=str,
        choices=["lr", "rf", "both"],
        default="both",
        help="Models to evaluate: 'lr' (Linear Regression), 'rf' (Random Forest), or 'both'. Default is 'both'."
    )
    parser.add_argument(
        "--rf-sample",
        type=float,
        default=0.2,
        help="Training sample fraction for Random Forest specifically to prevent OOM/slowness. Default is 0.2."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Configure Spark Session optimized for memory safety (12GB RAM, i3 CPU)
    # Using 6GB driver memory and 4GB executor memory as per User Global Rules
    spark = (
        SparkSession.builder.appName("CropYieldRepeatedEvaluation")
        .config("spark.driver.memory", "6g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .master("local[2]")  # 2 executor cores
        .getOrCreate()
    )
    
    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    report_path = "models/repeated_evaluation_report.md"
    
    if not os.path.exists(ml_ready_path):
        print(f"❌ Error: ML-ready dataset not found at {ml_ready_path}. Run preprocess_data.py or main.py first.", file=sys.stderr)
        spark.stop()
        sys.exit(1)
        
    print(f"Loading dataset from {ml_ready_path}...")
    df = spark.read.parquet(ml_ready_path)
    
    if args.sample < 1.0:
        print(f"Sampling {args.sample * 100:.1f}% of the dataset for the experiment...")
        df = df.sample(False, args.sample, seed=42)
        
    df.cache()
    total_records = df.count()
    print(f"Dataset loaded. Total records: {total_records:,}")
    
    # Split configurations to evaluate
    split_configs = [
        ("80-20", [0.8, 0.2]),
        ("50-50", [0.5, 0.5]),
        ("30-70", [0.3, 0.7])
    ]
    
    # Seeds to use for the iterations
    # Generating a list of deterministic seeds for reproducibility
    seeds = [42, 100, 2026, 999, 12345, 777, 888, 111, 222, 333]
    if args.iterations != 10:
        # Generate more seeds if iterations is different from 10
        import random
        random.seed(42)
        seeds = [random.randint(1, 100000) for _ in range(args.iterations)]
    else:
        seeds = seeds[:args.iterations]
        
    # Results dictionary to store all runs
    results = {}
    
    # Set up evaluators
    eval_rmse = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="rmse")
    eval_mae = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="mae")
    eval_r2 = RegressionEvaluator(labelCol="yield_lb_acre", predictionCol="prediction", metricName="r2")
    
    # Start evaluation loop
    overall_start_time = time.time()
    
    for split_name, ratios in split_configs:
        print(f"\n==================================================")
        print(f" Evaluating Split Ratio: {split_name} (Train/Test: {ratios[0]*100:.0f}/{ratios[1]*100:.0f})")
        print(f"==================================================")
        
        results[split_name] = {
            "lr": {"rmse": [], "mae": [], "r2": [], "time": []},
            "rf": {"rmse": [], "mae": [], "r2": [], "time": []}
        }
        
        for i in range(args.iterations):
            seed = seeds[i]
            print(f"\n--- Iteration {i+1}/{args.iterations} | Seed: {seed} ---")
            
            # Split dataset
            train_df, test_df = df.randomSplit(ratios, seed=seed)
            train_df.cache()
            test_df.cache()
            
            # 1. Linear Regression
            if args.models in ["lr", "both"]:
                print("  Training Linear Regression...")
                start_lr = time.time()
                lr = LinearRegression(
                    featuresCol="features",
                    labelCol="yield_lb_acre",
                    predictionCol="prediction"
                )
                lr_model = lr.fit(train_df)
                lr_predictions = lr_model.transform(test_df)
                
                lr_rmse = eval_rmse.evaluate(lr_predictions)
                lr_mae = eval_mae.evaluate(lr_predictions)
                lr_r2 = eval_r2.evaluate(lr_predictions)
                elapsed_lr = time.time() - start_lr
                
                print(f"    LR: R² = {lr_r2:.4f} | RMSE = {lr_rmse:.2f} | Time = {elapsed_lr:.2f}s")
                results[split_name]["lr"]["rmse"].append(lr_rmse)
                results[split_name]["lr"]["mae"].append(lr_mae)
                results[split_name]["lr"]["r2"].append(lr_r2)
                results[split_name]["lr"]["time"].append(elapsed_lr)
                
            # 2. Random Forest Regressor
            if args.models in ["rf", "both"]:
                print("  Training Random Forest...")
                start_rf = time.time()
                
                # Check if we should sample training data for RF to optimize memory/speed
                if args.rf_sample < 1.0:
                    rf_train_df = train_df.sample(False, args.rf_sample, seed=seed)
                else:
                    rf_train_df = train_df
                
                rf = RandomForestRegressor(
                    featuresCol="features",
                    labelCol="yield_lb_acre",
                    predictionCol="prediction",
                    numTrees=25,
                    maxDepth=6,
                    maxBins=1100,
                    seed=seed
                )
                
                try:
                    rf_model = rf.fit(rf_train_df)
                    rf_predictions = rf_model.transform(test_df)
                    
                    rf_rmse = eval_rmse.evaluate(rf_predictions)
                    rf_mae = eval_mae.evaluate(rf_predictions)
                    rf_r2 = eval_r2.evaluate(rf_predictions)
                    elapsed_rf = time.time() - start_rf
                    
                    print(f"    RF: R² = {rf_r2:.4f} | RMSE = {rf_rmse:.2f} | Time = {elapsed_rf:.2f}s")
                    results[split_name]["rf"]["rmse"].append(rf_rmse)
                    results[split_name]["rf"]["mae"].append(rf_mae)
                    results[split_name]["rf"]["r2"].append(rf_r2)
                    results[split_name]["rf"]["time"].append(elapsed_rf)
                except Exception as e:
                    print(f"    ❌ RF Training failed on seed {seed}: {e}")
                    
            train_df.unpersist()
            test_df.unpersist()
            
    df.unpersist()
    total_elapsed = time.time() - overall_start_time
    print(f"\n==================================================")
    print(f" Evaluation Completed in {total_elapsed/60:.2f} minutes")
    print(f"==================================================")
    
    # Calculate Averages and Standard Deviations
    summary_data = []
    
    for split_name in results:
        for model_name in ["lr", "rf"]:
            if args.models != "both" and model_name != args.models:
                continue
                
            metrics = results[split_name][model_name]
            if not metrics["r2"]:
                continue
                
            n = len(metrics["r2"])
            avg_r2 = sum(metrics["r2"]) / n
            avg_rmse = sum(metrics["rmse"]) / n
            avg_mae = sum(metrics["mae"]) / n
            avg_time = sum(metrics["time"]) / n
            
            import math
            def std_dev(lst, avg):
                return math.sqrt(sum((x - avg) ** 2 for x in lst) / max(1, len(lst) - 1)) if len(lst) > 1 else 0.0
                
            std_r2 = std_dev(metrics["r2"], avg_r2)
            std_rmse = std_dev(metrics["rmse"], avg_rmse)
            std_mae = std_dev(metrics["mae"], avg_mae)
            
            summary_data.append({
                "split": split_name,
                "model": "Linear Regression" if model_name == "lr" else "Random Forest",
                "r2": f"{avg_r2:.4f} ± {std_r2:.4f}",
                "rmse": f"{avg_rmse:.2f} ± {std_rmse:.2f}",
                "mae": f"{avg_mae:.2f} ± {std_mae:.2f}",
                "time": f"{avg_time:.2f}s"
            })
            
    # Print Markdown Table to Standard Out
    print("\nSUMMARY OF RESULTS:")
    print("-" * 100)
    print(f"{'Split Ratio':<12} | {'Model':<20} | {'R-squared (R²)':<20} | {'RMSE (lbs/acre)':<20} | {'MAE (lbs/acre)':<20} | {'Avg Time':<10}")
    print("-" * 100)
    for row in summary_data:
        print(f"{row['split']:<12} | {row['model']:<20} | {row['r2']:<20} | {row['rmse']:<20} | {row['mae']:<20} | {row['time']:<10}")
    print("-" * 100)
    
    # Save Report to models/repeated_evaluation_report.md
    print(f"\nSaving detailed report to {report_path}...")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write("# Repeated Model Evaluation & Split Ratio Stability Report\n\n")
        f.write(f"This report documents the repeated evaluation of crop yield prediction models across three split ratios (80-20, 50-50, 30-70) over {args.iterations} iterations with random seeds.\n\n")
        f.write("## Experiment Setup\n")
        f.write(f"- **Total Base Dataset Records:** {total_records:,}\n")
        f.write(f"- **Dataset Sample Fraction:** {args.sample * 100:.1f}%\n")
        f.write(f"- **Iterations Per Split:** {args.iterations}\n")
        if args.models in ["rf", "both"] and args.rf_sample < 1.0:
            f.write(f"- **Random Forest Train Sample Fraction:** {args.rf_sample * 100:.1f}% (for memory safety and performance)\n")
        f.write(f"- **Random Seeds Used:** `{seeds}`\n\n")
        
        f.write("## Overall Performance Summary\n\n")
        f.write("| Split Ratio | Model | R-squared ($R^2$) | RMSE (lbs/acre) | MAE (lbs/acre) | Avg Train Time |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for row in summary_data:
            f.write(f"| {row['split']} | {row['model']} | {row['r2']} | {row['rmse']} | {row['mae']} | {row['time']} |\n")
            
        f.write("\n## Iteration Details\n")
        for split_name in results:
            f.write(f"\n### Split Ratio: {split_name}\n")
            for model_name in ["lr", "rf"]:
                if args.models != "both" and model_name != args.models:
                    continue
                metrics = results[split_name][model_name]
                if not metrics["r2"]:
                    continue
                
                model_label = "Linear Regression" if model_name == "lr" else "Random Forest"
                f.write(f"\n#### {model_label}\n")
                f.write("| Iteration | Seed | $R^2$ | RMSE | MAE | Train Time |\n")
                f.write("| :---: | :---: | :---: | :---: | :---: | :---: |\n")
                for idx in range(len(metrics["r2"])):
                    f.write(f"| {idx+1} | {seeds[idx]} | {metrics['r2'][idx]:.5f} | {metrics['rmse'][idx]:.2f} | {metrics['mae'][idx]:.2f} | {metrics['time'][idx]:.2f}s |\n")
                    
        f.write(f"\n\n*Report generated on {time.strftime('%Y-%m-%d %H:%M:%S')}.*\n")
        
    print("Report written successfully!")
    spark.stop()

if __name__ == "__main__":
    main()
