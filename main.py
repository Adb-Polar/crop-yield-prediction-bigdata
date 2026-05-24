#!/usr/bin/env python3
"""
Master Orchestration Script - Crop Yield Prediction Pipeline

This script executes the sequential stages of the PySpark data cleaning,
integration, and merging pipeline to construct the final master modeling dataset.
"""

import os
import sys
import time
import subprocess

# Define the sequence of pipeline scripts and their corresponding output directories
PIPELINE_STEPS = [
    ("Stage 1: Crop Data Cleaning", "src/jobs/cleaning/crops_cleaning.py", "cleaned_data/crops_clean_parquet"),
    ("Stage 2: Soil Data Cleaning", "src/jobs/cleaning/soil_cleaning.py", "cleaned_data/soil_clean_parquet"),
    ("Stage 3: Add FIPS to Soil", "src/jobs/cleaning/add_fips_to_soil.py", "cleaned_data/soil_with_fips_parquet"),
    ("Stage 4: Join Crops and Soil", "src/jobs/cleaning/join_crops_soil.py", "cleaned_data/crops_soil_joined_parquet"),
    ("Stage 5: Weather County Mapping & Cleaning", "src/jobs/cleaning/weather_county_cleaning.py", "cleaned_data/weather_county_clean_parquet"),
    ("Stage 6: Impute County Weather", "src/jobs/cleaning/impute_county_weather.py", "cleaned_data/weather_county_imputed_parquet"),
    ("Stage 7: Merge All Data (Master Modeling Dataset)", "src/jobs/cleaning/merge_all_data.py", "cleaned_data/master_modeling_dataset_parquet"),
    ("Stage 8: ML Data Preprocessing", "src/jobs/cleaning/preprocess_data.py", "cleaned_data/ml_ready_dataset_parquet"),
    ("Stage 9: Model Training", "src/jobs/training/train_model.py", "models"),
    ("Stage 10: Model Hyperparameter Tuning", "src/jobs/training/tune_model.py", "models/best_tuned_model"),
    ("Stage 11: Model Evaluation", "src/jobs/training/evaluate_saved_model_simplified.py", "models/evaluation"),
]

def print_header(title):
    border = "=" * 80
    print(f"\n{border}")
    print(f" {title.center(78)}")
    print(f"{border}\n")

def run_step(name, script_path):
    print(f"Starting {name}...")
    print(f"   Script: {script_path}")
    
    if not os.path.exists(script_path):
        print(f"Error: Script not found at {script_path}", file=sys.stderr)
        return False, 0.0

    start_time = time.time()
    
    # Run the script using the current python executable (virtualenv context)
    try:
        process = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        # Read output in real-time
        for line in process.stdout:
            print(f"   [LOG] {line}", end="")
            
        process.wait()
        
        elapsed_time = time.time() - start_time
        
        if process.returncode == 0:
            print(f"\n{name} completed successfully in {elapsed_time:.2f} seconds.")
            return True, elapsed_time
        else:
            print(f"\n{name} failed with return code {process.returncode} after {elapsed_time:.2f} seconds.", file=sys.stderr)
            return False, elapsed_time
            
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"\nException occurred while executing {name}: {e}", file=sys.stderr)
        return False, elapsed_time

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run the Crop Yield Prediction data pipeline.")
    parser.add_argument("-f", "--force", action="store_true", help="Force execution of all stages, bypassing cached output checks.")
    parser.add_argument("-fr", "--force-retrain", action="store_true", help="Force retraining and evaluation of all models, bypassing cached model checks.")
    parser.add_argument("-fft", "--force-fine-tune", action="store_true", help="Force only the hyperparameter fine-tuning and evaluation stages, bypassing cached model checks.")
    args = parser.parse_args()

    print_header("Crop Yield Prediction: Data Ingestion, Integration & Modeling Pipeline")
    
    total_start_time = time.time()
    successful_steps = []
    failed_step = None
    
    for name, script_path, output_dir in PIPELINE_STEPS:
        skip = False
        
        if name == "Stage 9: Model Training":
            # Skip if both baseline models exist and we are not forcing retrain/everything
            lr_exists = os.path.exists("models/linear_regression_model")
            rf_exists = os.path.exists("models/random_forest_model")
            if lr_exists and rf_exists and not args.force and not args.force_retrain:
                skip = True
        elif name == "Stage 10: Model Hyperparameter Tuning":
            # Skip if best tuned model exists and we are not forcing retrain/fine-tuning/everything
            best_exists = os.path.exists("models/best_tuned_model")
            if best_exists and not args.force and not args.force_retrain and not args.force_fine_tune:
                skip = True
        elif name == "Stage 11: Model Evaluation":
            # Skip if models and the training summary exist and we are not forcing evaluation/retraining/fine-tuning/everything
            lr_exists = os.path.exists("models/linear_regression_model")
            rf_exists = os.path.exists("models/random_forest_model")
            summary_exists = os.path.exists("models/model_training_summary.md")
            if lr_exists and rf_exists and summary_exists and not args.force and not args.force_retrain and not args.force_fine_tune:
                skip = True
        else:
            # Check if the output parquet exists and is valid (_SUCCESS marker is present)
            success_marker = os.path.join(output_dir, "_SUCCESS")
            if not args.force and os.path.exists(success_marker):
                skip = True

        if skip:
            print(f"Skipping {name} (already exists / cached).")
            successful_steps.append((name, 0.0, "SKIPPED"))
            continue

        success, elapsed = run_step(name, script_path)
        if success:
            successful_steps.append((name, elapsed, "SUCCESS"))
        else:
            failed_step = name
            break
            
    total_elapsed = time.time() - total_start_time
    
    print_header("Pipeline Execution Summary")
    
    for name, elapsed, status in successful_steps:
        if status == "SKIPPED":
            print(f"   - {name:<60} SKIPPED")
        else:
            print(f"   - {name:<60} SUCCESS ({elapsed:.2f}s)")
        
    if failed_step:
        print(f"   - {failed_step:<60} FAILED")
        print("\nPipeline execution halted due to step failure.")
        sys.exit(1)
    else:
        print(f"\nPipeline executed successfully in {total_elapsed:.2f} seconds!")
        print("   Final ML-ready dataset is ready at: cleaned_data/ml_ready_dataset_parquet")
        print("   Trained models and evaluations are saved in: models/")
        sys.exit(0)

if __name__ == "__main__":
    main()

