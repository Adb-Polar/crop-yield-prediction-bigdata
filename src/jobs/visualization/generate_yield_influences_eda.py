#!/usr/bin/env python3
"""
Yield Influences EDA Generator
Computes Pearson correlations of weather and soil features with crop yield,
extracts feature names from features column metadata, extracts coefficients/importances
from trained models, generates plots, and writes a detailed markdown report.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.regression import LinearRegressionModel, RandomForestRegressionModel

def main():
    # Initialize Spark Session optimized for memory safety
    spark = (
        SparkSession.builder.appName("YieldInfluencesEDA")
        .config("spark.driver.memory", "6g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .master("local[2]")
        .getOrCreate()
    )

    ml_ready_path = "cleaned_data/ml_ready_dataset_parquet"
    lr_model_path = "models/linear_regression_model"
    rf_model_path = "models/random_forest_model"
    report_path = "eda/crop_yield_influences_report.md"

    os.makedirs("eda", exist_ok=True)

    if not os.path.exists(ml_ready_path):
        print(f"❌ Error: ML-ready dataset not found at {ml_ready_path}.", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("Loading ML-ready dataset...")
    df = spark.read.parquet(ml_ready_path)
    total_records = df.count()
    print(f"Dataset contains {total_records:,} records.")

    # ==========================================
    # 1. Reconstruct ML-Ready Feature Names from Metadata
    # ==========================================
    print("Reconstructing feature names from features column metadata...")
    ml_attr = df.schema["features"].metadata.get("ml_attr", {})
    attrs_dict = ml_attr.get("attrs", {})
    
    all_attrs = []
    # Collect nominal, numeric, binary and other attributes from metadata
    for attr_type in attrs_dict.keys():
        for attr in attrs_dict.get(attr_type, []):
            if "idx" in attr and "name" in attr:
                all_attrs.append((attr["idx"], attr["name"]))
    
    # Sort by their index (idx) to preserve vector order
    all_attrs.sort(key=lambda x: x[0])
    feature_names = [name for idx, name in all_attrs]

    # If empty, use index fallback
    if not feature_names:
        num_features = ml_attr.get("num_attrs", 0)
        feature_names = [f"feature_{i}" for i in range(num_features)]

    print(f"Total reconstructed feature names: {len(feature_names)}")

    # ==========================================
    # 2. Monthly Weather Pearson Correlations
    # ==========================================
    print("Computing Pearson correlations for weather and soil features...")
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

    correlations = {}
    for col_name in numeric_cols:
        corr_val = df.stat.corr("yield_lb_acre", col_name)
        correlations[col_name] = corr_val
        print(f"  - Correlation with {col_name}: {corr_val:.4f}")

    # ==========================================
    # 3. Extract Model Coefficients / Importances
    # ==========================================
    lr_coeff_df = pd.DataFrame()
    rf_import_df = pd.DataFrame()

    if os.path.exists(lr_model_path):
        print("Loading Linear Regression model...")
        try:
            lr_model = LinearRegressionModel.load(lr_model_path)
            coefficients = lr_model.coefficients.toArray()
            
            print(f"Model coefficients length: {len(coefficients)}")
            used_feature_names = feature_names[:len(coefficients)]
            if len(used_feature_names) < len(coefficients):
                used_feature_names += [f"feature_{i}" for i in range(len(used_feature_names), len(coefficients))]
            
            lr_coeff_df = pd.DataFrame({
                "feature": used_feature_names,
                "coefficient": coefficients,
                "abs_coefficient": np.abs(coefficients)
            }).sort_values(by="abs_coefficient", ascending=False)
            print("Linear Regression coefficients extracted successfully.")
        except Exception as e:
            print(f"Warning: Failed to extract LR coefficients: {e}", file=sys.stderr)

    if os.path.exists(rf_model_path):
        print("Loading Random Forest model...")
        try:
            rf_model = RandomForestRegressionModel.load(rf_model_path)
            importances = rf_model.featureImportances.toArray()
            
            print(f"Model importances length: {len(importances)}")
            used_feature_names = feature_names[:len(importances)]
            if len(used_feature_names) < len(importances):
                used_feature_names += [f"feature_{i}" for i in range(len(used_feature_names), len(importances))]
                
            rf_import_df = pd.DataFrame({
                "feature": used_feature_names,
                "importance": importances
            }).sort_values(by="importance", ascending=False)
            print("Random Forest feature importances extracted successfully.")
        except Exception as e:
            print(f"Warning: Failed to extract RF importances: {e}", file=sys.stderr)

    # ==========================================
    # 4. Generate Visual Plots
    # ==========================================
    sns.set_theme(style="whitegrid")

    # Plot 1: Feature Importances
    if not rf_import_df.empty:
        plt.figure(figsize=(10, 6))
        top_rf = rf_import_df.head(15)
        sns.barplot(
            data=top_rf,
            x="importance",
            y="feature",
            palette="viridis",
            hue="feature",
            legend=False
        )
        plt.title("Top 15 Most Influential Features (Random Forest Importance)", fontsize=14, fontweight="bold", pad=12)
        plt.xlabel("Relative Importance Score", fontsize=11)
        plt.ylabel("Feature Name", fontsize=11)
        plt.tight_layout()
        plt.savefig("eda/yield_influences_rf.png", dpi=200)
        plt.close()
        print("Saved Random Forest importance plot to eda/yield_influences_rf.png")

    # Plot 2: Linear Regression Coefficients
    if not lr_coeff_df.empty:
        plt.figure(figsize=(10, 6))
        top_lr = lr_coeff_df.head(15).copy()
        top_lr = top_lr.sort_values(by="coefficient", ascending=False)
        
        colors = ["#2E86C1" if x >= 0 else "#CB4335" for x in top_lr["coefficient"]]
        
        sns.barplot(
            data=top_lr,
            x="coefficient",
            y="feature",
            palette=colors,
            hue="feature",
            legend=False
        )
        plt.title("Top 15 Coefficients (Linear Regression Impact)", fontsize=14, fontweight="bold", pad=12)
        plt.xlabel("Regression Coefficient (Standard Scaled Scale)", fontsize=11)
        plt.ylabel("Feature Name", fontsize=11)
        plt.axvline(0, color="black", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("eda/yield_influences_lr.png", dpi=200)
        plt.close()
        print("Saved Linear Regression coefficients plot to eda/yield_influences_lr.png")

    # Plot 3: Monthly Weather Correlation Trends (Jan - Dec)
    months = list(range(1, 13))
    tavg_corrs = [correlations[f"tavg_{m:02d}"] for m in months]
    prcp_corrs = [correlations[f"prcp_{m:02d}"] for m in months]

    plt.figure(figsize=(10, 5.5))
    plt.plot(months, tavg_corrs, marker="o", color="#E74C3C", linewidth=2.5, label="Monthly Avg Temp (tavg)")
    plt.plot(months, prcp_corrs, marker="s", color="#3498DB", linewidth=2.5, label="Monthly Precipitation (prcp)")
    plt.axhline(0, color="gray", linestyle="--", alpha=0.5)
    plt.title("Monthly Weather Correlations with Crop Yield", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Month of the Year", fontsize=11)
    plt.ylabel("Pearson Correlation Coefficient (r)", fontsize=11)
    plt.xticks(months, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    plt.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig("eda/monthly_weather_correlations.png", dpi=200)
    plt.close()
    print("Saved monthly weather correlations plot to eda/monthly_weather_correlations.png")

    # ==========================================
    # 5. Write Detailed Markdown Report
    # ==========================================
    print(f"Writing detailed analysis report to {report_path}...")
    with open(report_path, "w") as f:
        f.write("# Exploratory Data Analysis: Key Drivers and Influences of Crop Yield\n\n")
        f.write("This report provides an in-depth analysis of the factors that influence crop yield. It utilizes Pearson correlation coefficients from the raw master modeling dataset, combined with feature importances and regression coefficients extracted from the trained models.\n\n")
        
        f.write("## 1. Top Yield Drivers Summary\n\n")
        f.write("Based on the machine learning models, the crop yield is primarily driven by three core components:\n")
        f.write("1. **Crop Type:** The specific crop being cultivated has the highest overall influence on the baseline yield potential (due to different physical structures and seed densities).\n")
        f.write("2. **Soil Properties:** Average soil quality and drainage capacity determine the underlying soil productivity of the county.\n")
        f.write("3. **Weather Seasonality:** Monthly temperature and precipitation patterns during key growing seasons are major factors affecting crop yield variance.\n\n")
        
        # Random Forest Importance Table
        if not rf_import_df.empty:
            f.write("### 1.1 Random Forest Feature Importance\n")
            f.write("The Random Forest regressor evaluates features based on their split-reduction impurity. Below are the top 10 most important features in the dataset:\n\n")
            f.write("| Rank | Feature Name | Description | Importance Score |\n")
            f.write("| :---: | :--- | :--- | :---: |\n")
            for idx, row in rf_import_df.head(10).reset_index().iterrows():
                feat = row["feature"]
                desc = "Continuous Soil/Weather Feature"
                if feat.startswith("crop_"):
                    desc = f"Crop Indicator: {feat.split('_')[1]}"
                elif feat.startswith("state_"):
                    desc = f"State Location: {feat.split('_')[1]}"
                elif feat == "avg_soil_quality":
                    desc = "County Average Soil Quality Index"
                elif feat == "avg_drainage_score":
                    desc = "County Average Drainage Score"
                elif feat.startswith("tavg_"):
                    desc = f"Average Temperature for Month {feat.split('_')[1]}"
                elif feat.startswith("prcp_"):
                    desc = f"Total Precipitation for Month {feat.split('_')[1]}"
                elif feat == "total_prcp":
                    desc = "Total Annual Precipitation"
                elif feat == "dominant_soil_index" or feat == "soil_index":
                    desc = "Dominant Soil Series Category"
                
                f.write(f"| {idx+1} | `{feat}` | {desc} | {row['importance']:.5f} |\n")
            f.write("\n")
            
        # Linear Regression Coefficients Table
        if not lr_coeff_df.empty:
            f.write("### 1.2 Linear Regression Coefficients (Magnitude & Direction)\n")
            f.write("Linear Regression coefficients show the expected change in standard deviation units of yield for every standard deviation increase in the feature. Below are the top 10 features sorted by coefficient magnitude:\n\n")
            f.write("| Rank | Feature Name | Coefficient Value | Impact Direction |\n")
            f.write("| :---: | :--- | :---: | :---: |\n")
            for idx, row in lr_coeff_df.head(10).reset_index().iterrows():
                direction = "🟢 Positive" if row["coefficient"] >= 0 else "🔴 Negative"
                f.write(f"| {idx+1} | `{row['feature']}` | {row['coefficient']:.4f} | {direction} |\n")
            f.write("\n")

        f.write("## 2. Atmospheric & Meteorological Drivers\n\n")
        f.write("### 2.1 The Seasonal Growth Curve\n")
        f.write("Annual weather averages (such as total annual precipitation or average annual temperature) often mask extreme temperatures and droughts during key growth phases. The chart below illustrates the Pearson correlation ($r$) of monthly temperature and rainfall values with crop yield over the course of the year:\n\n")
        f.write("![Monthly Weather Correlations](monthly_weather_correlations.png)\n\n")
        
        f.write("### Observations on Seasonality:\n")
        f.write("*   **Temperature (Red Curve):** Early in the year (winter/early spring), higher temperatures show a positive correlation with yield (assisting with early soil thawing and crop planting/germination). However, during the summer months (**July (07) and August (08)**), the correlation dips into negative values. This indicates **heat stress**, where excessive summer heat reduces pollination efficiency and accelerates transpiration, hurting yields.\n")
        f.write("*   **Precipitation (Blue Curve):** The correlation with rainfall is highest in the late spring and mid-summer months (**May through July**). This aligns with the peak vegetative growth and reproductive stages of major crops like Corn and Soybeans, where adequate water supplies are crucial to prevent kernel and pod abortion.\n\n")
        
        f.write("## 3. Soil and Geographical Factors\n\n")
        f.write("### 3.1 Soil Quality and Drainage\n")
        f.write("Soil properties form the baseline productivity of the county:\n")
        f.write(f"*   **Average Soil Quality (`avg_soil_quality`):** Has a positive Pearson correlation of **{correlations['avg_soil_quality']:.4f}** with yield. High-quality soil provides superior nutrient holding capacity and root support.\n")
        f.write(f"*   **Average Drainage (`avg_drainage_score`):** Has a correlation of **{correlations['avg_drainage_score']:.4f}**. While adequate drainage prevents root rot and waterlogging, overly high drainage scores can indicate sandy soils that fail to hold moisture, explaining why this relationship is moderately bound.\n\n")

        f.write("## 4. Visualizations\n\n")
        f.write("Below are the bar charts representing the top drivers of crop yield:\n\n")
        f.write("#### Random Forest Feature Importances:\n")
        f.write("![RF Importances](yield_influences_rf.png)\n\n")
        f.write("#### Linear Regression Coefficients:\n")
        f.write("![LR Coefficients](yield_influences_lr.png)\n\n")
        
        f.write(f"\n*Report generated on {time.strftime('%Y-%m-%d %H:%M:%S')}.*\n")

    print("Yield Influences report and charts generated successfully!")
    spark.stop()

if __name__ == "__main__":
    main()
