#!/usr/bin/env python3
"""
Data Cleaning Walkthrough Generator
Loads pre-cleaned (raw) and cleaned samples (10 rows) of the crops, soil,
and weather datasets, as well as the integrated Master Modeling Dataset.
Formats them as markdown tables, describes their processing and integration,
and writes the output to data_cleaning_comparison.md.
"""

import os
import sys
from pyspark.sql import SparkSession

def df_to_markdown(df):
    """Converts a pandas DataFrame to a markdown table (no external dependency)."""
    headers = list(df.columns)
    md = "| " + " | ".join(headers) + " |\n"
    md += "| " + " | ".join(["---"] * len(headers)) + " |\n"
    for _, row in df.iterrows():
        cells = []
        for x in row.values:
            val_str = str(x).replace("\n", " ").replace("|", "\\|")
            # Truncate extremely long strings for clean table layouts
            if len(val_str) > 30:
                val_str = val_str[:27] + "..."
            cells.append(val_str)
        md += "| " + " | ".join(cells) + " |\n"
    return md

def main():
    # Initialize Spark Session optimized for memory safety
    spark = (
        SparkSession.builder.appName("DataCleaningWalkthrough")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    # Input/Output paths
    crops_raw_path = "raw_data/parquet/crops_raw_parquet"
    crops_clean_path = "cleaned_data/crops_clean_parquet"
    
    soil_raw_path = "raw_data/parquet/soil_raw_parquet"
    soil_clean_path = "cleaned_data/soil_clean_parquet"
    
    weather_raw_path = "raw_data/parquet/weather_raw_parquet"
    weather_clean_path = "cleaned_data/weather_county_clean_parquet"
    
    master_modeling_path = "cleaned_data/master_modeling_dataset_parquet"
    
    output_report_path = "data_cleaning_comparison.md"

    # Verify paths exist
    paths = [
        crops_raw_path, crops_clean_path, 
        soil_raw_path, soil_clean_path, 
        weather_raw_path, weather_clean_path,
        master_modeling_path
    ]
    for p in paths:
        if not os.path.exists(p):
            print(f"❌ Error: Required directory not found at {p}. Please verify pipeline runs first.", file=sys.stderr)
            spark.stop()
            sys.exit(1)

    print("Extracting 10-row samples...")
    
    # 1. Crops Data
    crops_raw_sample = spark.read.parquet(crops_raw_path).limit(10).toPandas()
    crops_clean_sample = spark.read.parquet(crops_clean_path).limit(10).toPandas()
    
    # 2. Soil Data
    soil_raw_sample = spark.read.parquet(soil_raw_path).limit(10).toPandas()
    soil_clean_sample = spark.read.parquet(soil_clean_path).limit(10).toPandas()
    
    # 3. Weather Data
    weather_raw_sample = spark.read.parquet(weather_raw_path).limit(10).toPandas()
    weather_clean_sample = spark.read.parquet(weather_clean_path).limit(10).toPandas()
    
    # 4. Master Data
    master_sample = spark.read.parquet(master_modeling_path).limit(10).toPandas()

    print("Generating comparison tables...")
    
    # Construct Markdown file contents
    md_content = """# Data Processing, Cleaning, & Integration Walkthrough

This document showcases the transition of our raw datasets (Crops, Soil, and Weather) into cleaned, structured, and integrated Parquet tables ready for merging and machine learning.

---

## 1. Crops Dataset Comparison

### 1.1 Pre-Cleaned (Raw) Crop Yield Sample (First 10 Rows)
*   **Source Location:** `raw_data/parquet/crops_raw_parquet`
*   **Key Characteristics:** Contains raw strings, commas in yield values, mixed reporting units, and national/state classifications.

""" + df_to_markdown(crops_raw_sample) + """

### 1.2 Cleaned Crop Yield Sample (First 10 Rows)
*   **Source Location:** `cleaned_data/crops_clean_parquet`
*   **Key Transformations Applied:**
    1.  **FIPS Code Construction:** Standardized `STATE_FIPS_CODE` (2-digit) and `COUNTY_CODE` (3-digit) are padded and concatenated to build a 5-digit US County `FIPS` identifier code.
    2.  **Unit Standardization:** Mixed crop yield values (`BU / ACRE`, `TONS / ACRE`, `BOXES / ACRE`) are converted into a standardized physical weight: **Pounds per Acre (lbs/acre)** (`yield_lb_acre`), accounting for crop-specific bushel/box weights.
    3.  **Outlier Filtering:** Crop-wise IQR outlier limits are applied to filter out severe failures or decimal point typos.

""" + df_to_markdown(crops_clean_sample) + """

---

## 2. Soil Dataset Comparison

### 2.1 Pre-Cleaned (Raw) Soil Sample (First 10 Rows)
*   **Source Location:** `raw_data/parquet/soil_raw_parquet`
*   **Key Characteristics:** Extracted from raw CSV records, contains text descriptions for drainage and categorical soil orders.

""" + df_to_markdown(soil_raw_sample) + """

### 2.2 Cleaned Soil Sample (First 10 Rows)
*   **Source Location:** `cleaned_data/soil_clean_parquet`
*   **Key Transformations Applied:**
    1.  **Null Removal:** Drop rows missing critical descriptors or `soil_score` values.
    2.  **Drainage Scoring:** Text descriptions (e.g., `"Well drained"`, `"Moderately well drained"`) are mapped into a numerical scale (`drainage_score` from `0.0` to `1.0`).
    3.  **County Aggregation:** Soil properties are grouped and averaged per county ID, selecting the dominant soil type series (`dominant_soil`) based on its prevalence.

""" + df_to_markdown(soil_clean_sample) + """

---

## 3. Weather Dataset Comparison

### 3.1 Pre-Cleaned (Raw) Weather Sample (First 10 Rows)
*   **Source Location:** `raw_data/parquet/weather_raw_parquet`
*   **Key Characteristics:** Weather station observations at daily intervals containing ID, coordinates, date, and metrics like TMAX, TMIN, and PRCP.

""" + df_to_markdown(weather_raw_sample) + """

### 3.2 Cleaned Weather Sample (First 10 Rows)
*   **Source Location:** `cleaned_data/weather_county_clean_parquet`
*   **Key Transformations Applied:**
    1.  **Spatial Geocoding (GeoPandas Join):** Daily weather station coordinates (`Latitude`/`Longitude`) are spatially intersected with US County polygons on the driver to associate each station with a county FIPS code.
    2.  **Spatio-Temporal Aggregation:** Daily station metrics are aggregated to the county FIPS level, producing annual minimum/maximum temperatures, average temperatures, and total precipitation totals.
    3.  **Annual & Monthly Structuring:** Prepares the data for monthly pivoting and imputation to capture key season-specific growth metrics.

""" + df_to_markdown(weather_clean_sample) + """

---

## 4. Final Integrated Master Modeling Dataset (First 10 Rows)
*   **Source Location:** `cleaned_data/master_modeling_dataset_parquet`
*   **Integration Method:** 
    1. Performs an inner join between the cleaned **Crops Table** and the geocoded/pivoted **Weather Table** on spatial (`FIPS`) and temporal (`year`) identifiers.
    2. Joins the resulting table with the static aggregated **Soil Table** on `FIPS`.
    3. The final result combines all features and target yields for model ingestion.

""" + df_to_markdown(master_sample) + """

---

## 5. Missing Data Imputation & Pipeline Robustness
To ensure that downstream Vector Assemblers do not crash due to missing values during modeling, a structured imputation protocol is executed during the ML preprocessing phase:

### 5.1 Soil Property Imputation
*   **Soil Quality & Drainage:** Missing values for `avg_soil_quality` and `avg_drainage_score` are filled using dataset-wide median values (approximately **53.40** and **0.89** respectively).
*   **Dominant Soil Class:** Missing categorical soil series names (`dominant_soil`) are filled with the placeholder label `"Unknown"`.

### 5.2 Monthly Weather Coalescing (Annual Fallbacks)
Counties that lack reporting stations for specific months would otherwise introduce nulls. The pipeline implements a coalescing fallback loop:
*   **Temperature (`tavg_01` to `tavg_12`):** If a monthly average temperature is null, it falls back to the county's annual average temperature (`avg_tavg`). If still null, it defaults to a constant of `15.0°C`.
*   **Precipitation (`prcp_01` to `prcp_12`):** If a monthly precipitation value is null, it falls back to the pro-rated annual precipitation (`total_prcp / 12.0`). If still null, it defaults to `0.0 mm`.

*Walkthrough report generated automatically by generate_data_cleaning_walkthrough.py.*
"""

    print(f"Writing walkthrough report to {output_report_path}...")
    with open(output_report_path, "w") as f:
        f.write(md_content)
        
    spark.stop()
    print("Walkthrough generation completed successfully!")

if __name__ == "__main__":
    main()
