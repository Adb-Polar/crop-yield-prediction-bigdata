#!/usr/bin/env python3
import sys
import os
import math
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def main():
    # Initialize Spark Session optimized for local machine (12GB RAM, i3 CPU)
    spark = (
        SparkSession.builder.appName("CropWeatherEDA")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .master("local[2]")
        .getOrCreate()
    )

    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    output_dir = "eda/crop_weather_analysis"
    summary_path = "eda/crop_weather_analysis_summary.md"

    os.makedirs(output_dir, exist_ok=True)

    print("Loading master modeling dataset...")
    try:
        df = spark.read.parquet(master_modeling_path)
    except Exception as e:
        print(f"Error loading master dataset: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    print("Fetching unique crops...")
    crops_rows = df.select("crop").distinct().orderBy("crop").collect()
    crops = [row["crop"] for row in crops_rows]
    print(f"Found {len(crops)} crops: {crops}")

    summary_data = []

    # Apply modern visualization settings
    sns.set_theme(style="whitegrid")
    
    for i, crop in enumerate(crops, 1):
        print(f"\n[{i}/{len(crops)}] Processing crop: {crop}")
        crop_df = df.filter(F.col("crop") == crop)
        count = crop_df.count()
        print(f"  Record count: {count}")
        
        if count == 0:
            print(f"  Skipping {crop} (0 records)")
            continue

        # 1. Compute Pearson correlations in Spark
        weather_cols = ["avg_tmax", "avg_tmin", "avg_tavg", "total_prcp"]
        correlations = {}
        for col_name in weather_cols:
            try:
                corr_val = crop_df.stat.corr("yield_lb_acre", col_name)
                # Handle NaN
                if math.isnan(corr_val):
                    correlations[col_name] = None
                else:
                    correlations[col_name] = corr_val
            except Exception as e:
                print(f"  Warning: could not compute correlation for {col_name}: {e}")
                correlations[col_name] = None

        # Store for summary
        summary_data.append({
            "crop": crop,
            "count": count,
            "corr_tmax": correlations["avg_tmax"],
            "corr_tmin": correlations["avg_tmin"],
            "corr_tavg": correlations["avg_tavg"],
            "corr_prcp": correlations["total_prcp"]
        })

        # 2. Get samples for plotting
        # Limit sample sizes to prevent driver memory issues (maximum 5000 records)
        sample_limit = 5000
        fraction = min(1.0, float(sample_limit) / count)
        
        print("  Sampling data for plotting...")
        plot_df_pd = (
            crop_df.select("year", "yield_lb_acre", "avg_tmax", "avg_tmin", "avg_tavg", "total_prcp")
            .sample(False, fraction, seed=42)
            .toPandas()
        )
        
        # Aggregate yearly data for trend plotting
        yearly_df_pd = (
            crop_df.groupBy("year")
            .agg(F.avg("yield_lb_acre").alias("avg_yield"))
            .orderBy("year")
            .toPandas()
        )

        # 3. Create visual plots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Yield vs avg_tavg
        ax1 = axes[0, 0]
        if len(plot_df_pd) >= 10 and plot_df_pd["avg_tavg"].nunique() > 1:
            try:
                # Use regplot with quadratic order if enough records, else linear
                order_val = 2 if len(plot_df_pd) >= 50 else 1
                sns.regplot(
                    data=plot_df_pd,
                    x="avg_tavg",
                    y="yield_lb_acre",
                    order=order_val,
                    scatter_kws={"s": 15, "alpha": 0.5, "color": "#E74C3C"},
                    line_kws={"color": "#C0392B", "linewidth": 2},
                    ax=ax1
                )
            except Exception:
                sns.scatterplot(
                    data=plot_df_pd,
                    x="avg_tavg",
                    y="yield_lb_acre",
                    color="#E74C3C",
                    alpha=0.5,
                    s=15,
                    ax=ax1
                )
        else:
            sns.scatterplot(
                data=plot_df_pd,
                x="avg_tavg",
                y="yield_lb_acre",
                color="#E74C3C",
                ax=ax1
            )
        corr_tavg_str = f"r = {correlations['avg_tavg']:.3f}" if correlations['avg_tavg'] is not None else "r = N/A"
        ax1.set_title(f"Yield vs. Average Temperature ({corr_tavg_str})", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Average Temperature (°C)")
        ax1.set_ylabel("Yield (lbs/acre)")

        # Plot 2: Yield vs total_prcp
        ax2 = axes[0, 1]
        if len(plot_df_pd) >= 10 and plot_df_pd["total_prcp"].nunique() > 1:
            try:
                order_val = 2 if len(plot_df_pd) >= 50 else 1
                sns.regplot(
                    data=plot_df_pd,
                    x="total_prcp",
                    y="yield_lb_acre",
                    order=order_val,
                    scatter_kws={"s": 15, "alpha": 0.5, "color": "#3498DB"},
                    line_kws={"color": "#2980B9", "linewidth": 2},
                    ax=ax2
                )
            except Exception:
                sns.scatterplot(
                    data=plot_df_pd,
                    x="total_prcp",
                    y="yield_lb_acre",
                    color="#3498DB",
                    alpha=0.5,
                    s=15,
                    ax=ax2
                )
        else:
            sns.scatterplot(
                data=plot_df_pd,
                x="total_prcp",
                y="yield_lb_acre",
                color="#3498DB",
                ax=ax2
            )
        corr_prcp_str = f"r = {correlations['total_prcp']:.3f}" if correlations['total_prcp'] is not None else "r = N/A"
        ax2.set_title(f"Yield vs. Total Precipitation ({corr_prcp_str})", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Total Precipitation (mm)")
        ax2.set_ylabel("Yield (lbs/acre)")

        # Plot 3: Correlation Bar Chart
        ax3 = axes[1, 0]
        corr_labels = ["Max Temp", "Min Temp", "Avg Temp", "Precipitation"]
        corr_values = [
            correlations["avg_tmax"] or 0.0,
            correlations["avg_tmin"] or 0.0,
            correlations["avg_tavg"] or 0.0,
            correlations["total_prcp"] or 0.0
        ]
        # Colors: Green for positive, Red for negative
        colors = ["#2ECC71" if val >= 0 else "#E74C3C" for val in corr_values]
        
        bars = ax3.bar(corr_labels, corr_values, color=colors, edgecolor="grey", width=0.5)
        ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax3.set_ylim(-1.0, 1.0)
        ax3.set_ylabel("Pearson Correlation Coefficient")
        ax3.set_title("Yield Correlation with Weather Factors", fontsize=12, fontweight="bold")
        
        # Add labels on top/bottom of bars
        for bar, val in zip(bars, corr_values):
            yval = bar.get_height()
            va_dir = "bottom" if yval >= 0 else "top"
            offset = 0.05 if yval >= 0 else -0.05
            ax3.text(
                bar.get_x() + bar.get_width()/2.0, 
                yval + offset, 
                f"{val:.3f}", 
                ha="center", 
                va=va_dir, 
                fontweight="bold",
                fontsize=10
            )

        # Plot 4: Historical Yield Trend
        ax4 = axes[1, 1]
        if len(yearly_df_pd) > 0:
            sns.lineplot(
                data=yearly_df_pd,
                x="year",
                y="avg_yield",
                marker="o",
                color="#27AE60",
                linewidth=2.5,
                ax=ax4
            )
            ax4.set_title("Average Yield Trend (1992 - 2021)", fontsize=12, fontweight="bold")
            ax4.set_xlabel("Year")
            ax4.set_ylabel("Average Yield (lbs/acre)")
        else:
            ax4.text(0.5, 0.5, "No temporal data", ha="center", va="center")
            ax4.set_title("Average Yield Trend", fontsize=12, fontweight="bold")

        # Layout adjustments
        plt.suptitle(f"{crop} Yield vs. Weather Factors EDA Dashboard\n(Total Records: {count:,})", fontsize=16, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        
        # Save image
        crop_file_name = crop.replace(" & ", "_").replace(" ", "_").lower()
        img_path = f"{output_dir}/{crop_file_name}_weather_analysis.png"
        plt.savefig(img_path, dpi=200)
        plt.close()
        print(f"  Dashboard saved to {img_path}")

    # 4. Generate the Summary Report Markdown
    print("\nGenerating correlation summary report...")
    summary_df = pd.DataFrame(summary_data)
    # Sort crops by absolute correlation with average temperature for display
    summary_df["abs_corr_tavg"] = summary_df["corr_tavg"].abs().fillna(0)
    summary_df = summary_df.sort_values(by="abs_corr_tavg", ascending=False)

    with open(summary_path, "w") as f:
        f.write("# Crop Yield vs. Weather Factors: Correlation & EDA Summary\n\n")
        f.write("This report summarizes the correlation analysis between crop yield (`yield_lb_acre`) and key weather factors across all 31 crops available in the master dataset.\n\n")
        
        f.write("## Weather Factors Key\n")
        f.write("- **Avg Max Temp (`avg_tmax`):** Annual average of daily maximum temperatures.\n")
        f.write("- **Avg Min Temp (`avg_tmin`):** Annual average of daily minimum temperatures.\n")
        f.write("- **Avg Temp (`avg_tavg`):** Annual average temperature.\n")
        f.write("- **Precipitation (`total_prcp`):** Total annual precipitation.\n\n")
        
        f.write("## Summary Correlation Table\n")
        f.write("The table below is sorted by the absolute value of the Pearson correlation coefficient between crop yield and **Average Temperature (`avg_tavg`)**.\n\n")
        
        f.write("| Crop | Total Records | Corr with Max Temp | Corr with Min Temp | Corr with Avg Temp | Corr with Precipitation | Dashboard Link |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        
        for idx, row in summary_df.iterrows():
            c = row["crop"]
            cnt = f"{int(row['count']):,}"
            c_tmax = f"{row['corr_tmax']:.4f}" if row['corr_tmax'] is not None else "N/A"
            c_tmin = f"{row['corr_tmin']:.4f}" if row['corr_tmin'] is not None else "N/A"
            c_tavg = f"{row['corr_tavg']:.4f}" if row['corr_tavg'] is not None else "N/A"
            c_prcp = f"{row['corr_prcp']:.4f}" if row['corr_prcp'] is not None else "N/A"
            
            crop_file_name = c.replace(" & ", "_").replace(" ", "_").lower()
            link = f"[View Dashboard](crop_weather_analysis/{crop_file_name}_weather_analysis.png)"
            
            f.write(f"| **{c}** | {cnt} | {c_tmax} | {c_tmin} | {c_tavg} | {c_prcp} | {link} |\n")
            
        f.write("\n\n## Key Observations & Analysis\n\n")
        
        # Identify top crops sensitive to temperature
        temp_sensitive = summary_df.sort_values(by="abs_corr_tavg", ascending=False).head(5)
        f.write("### Top 5 Most Temperature-Sensitive Crops (by |r| for Avg Temp)\n")
        for idx, row in temp_sensitive.iterrows():
            val = row["corr_tavg"]
            direction = "positive" if val >= 0 else "negative"
            f.write(f"- **{row['crop']}** (r = {val:.4f}, {direction} correlation)\n")
            
        # Identify top crops sensitive to precipitation
        summary_df["abs_corr_prcp"] = summary_df["corr_prcp"].abs().fillna(0)
        prcp_sensitive = summary_df.sort_values(by="abs_corr_prcp", ascending=False).head(5)
        f.write("\n### Top 5 Most Precipitation-Sensitive Crops (by |r| for Precip)\n")
        for idx, row in prcp_sensitive.iterrows():
            val = row["corr_prcp"]
            direction = "positive" if val >= 0 else "negative"
            f.write(f"- **{row['crop']}** (r = {val:.4f}, {direction} correlation)\n")
            
        f.write("\n\n*Report automatically generated by `generate_crop_weather_eda.py` on 2026-05-23.*\n")

    print(f"\nSummary report saved to {summary_path}")
    spark.stop()

if __name__ == "__main__":
    main()
