#!/usr/bin/env python3
import os
import sys
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, sum as spark_sum, round as spark_round, year, month, split, try_to_date, broadcast, coalesce, substring_index

def main():
    # Prioritize memory management for 12GB RAM & i3 processor
    spark = (
        SparkSession.builder.appName("WeatherCountyCleaning")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[2]")
        .getOrCreate()
    )

    parquet_input_path = "raw_data/parquet/weather_raw_parquet"
    shapefile_path = "raw_data/tl_2025_us_county/tl_2025_us_county.shp"
    parquet_output_path = "cleaned_data/weather_county_clean_parquet"

    print("Step 1: Extracting unique station coordinates from raw weather...")
    try:
        raw_weather_df = spark.read.parquet(parquet_input_path)
    except Exception as e:
        print(f"Error reading raw weather parquet: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    stations_df = raw_weather_df.select("ID", "Latitude", "Longitude").distinct()
    print("Collecting station coordinates to driver...")
    stations_pd = stations_df.toPandas()
    print(f"Loaded {len(stations_pd)} unique stations from weather dataset.")

    print("Step 2: Performing spatial join on driver using GeoPandas...")
    try:
        counties_gdf = gpd.read_file(shapefile_path)
    except Exception as e:
        print(f"Error reading shapefile: {e}", file=sys.stderr)
        spark.stop()
        sys.exit(1)

    if counties_gdf.crs != "EPSG:4269":
        print(f"Converting counties shapefile CRS from {counties_gdf.crs} to EPSG:4269...")
        counties_gdf = counties_gdf.to_crs("EPSG:4269")

    # Filter out stations with missing coordinates
    stations_pd = stations_pd.dropna(subset=["Latitude", "Longitude"])
    geometry = [Point(xy) for xy in zip(stations_pd["Longitude"], stations_pd["Latitude"])]
    stations_gdf = gpd.GeoDataFrame(stations_pd, geometry=geometry, crs="EPSG:4269")

    # Perform point-in-polygon spatial join
    print("Computing spatial intersection of stations and counties...")
    joined_gdf = gpd.sjoin(stations_gdf, counties_gdf[["GEOID", "geometry"]], how="inner", predicate="intersects")
    
    # Map station ID to 5-digit GEOID (FIPS)
    mapping_df_pd = pd.DataFrame(joined_gdf[["ID", "GEOID"]].rename(columns={"ID": "station_id", "GEOID": "fips"}))
    mapping_df_pd["fips"] = mapping_df_pd["fips"].astype(str).str.zfill(5)
    
    print(f"Successfully mapped {len(mapping_df_pd)} stations to county FIPS codes.")

    # Convert mapping back to Spark DataFrame
    mapping_df = spark.createDataFrame(mapping_df_pd)

    print("Step 3: Joining mapping to weather observations and cleaning metrics...")
    
    # Select and rename core elements
    weather_df = raw_weather_df.select(
        col("ID").alias("station_id"),
        col("DATE").alias("date"),
        col("TMAX").alias("tmax"),
        col("TMIN").alias("tmin"),
        col("PRCP").alias("prcp"),
        col("EVAP").alias("evap")
    )
    
    # Parse date and extract year and month
    weather_with_year = weather_df.withColumn("date_parsed", try_to_date(col("date"), "M/d/yyyy")) \
                                  .withColumn("year_parsed", year(col("date_parsed"))) \
                                  .withColumn("year_fallback", substring_index(col("date"), "/", -1).cast("int")) \
                                  .withColumn("year", coalesce(col("year_parsed"), col("year_fallback"))) \
                                  .withColumn("month_parsed", month(col("date_parsed"))) \
                                  .withColumn("month_fallback", split(col("date"), "/").getItem(0).cast("int")) \
                                  .withColumn("month", coalesce(col("month_parsed"), col("month_fallback")))
    
    # Filter years 1992-2021
    weather_filtered = weather_with_year.filter((col("year") >= 1992) & (col("year") <= 2021))

    # Scale core metrics (divide by 10)
    weather_scaled = weather_filtered.withColumn("tmax_scaled", col("tmax").cast("double") / 10.0) \
                                     .withColumn("tmin_scaled", col("tmin").cast("double") / 10.0) \
                                     .withColumn("prcp_scaled", col("prcp").cast("double") / 10.0) \
                                     .withColumn("evap_scaled", col("evap").cast("double") / 10.0)

    # Perform Broadcast Hash Join
    weather_joined = weather_scaled.join(broadcast(mapping_df), on="station_id", how="inner")

    print("Step 4: Aggregating weather observations by county and year...")
    # Group by FIPS, year, and month, aggregate
    weather_aggregated = weather_joined.groupBy("fips", "year", "month").agg(
        spark_round(avg("tmax_scaled"), 2).alias("avg_tmax"),
        spark_round(avg("tmin_scaled"), 2).alias("avg_tmin"),
        spark_round(avg((col("tmax_scaled") + col("tmin_scaled")) / 2.0), 2).alias("avg_tavg"),
        spark_round(spark_sum("prcp_scaled"), 2).alias("total_prcp"),
        spark_round(spark_sum("evap_scaled"), 2).alias("total_evap")
    )

    print(f"Step 5: Writing aggregated data to {parquet_output_path}...")
    # Write output to Parquet
    weather_aggregated.write.mode("overwrite").parquet(parquet_output_path)
    
    print("\nAggregation completed successfully!")
    
    # Show summary
    print(f"Total aggregated records: {weather_aggregated.count()}")
    weather_aggregated.orderBy("fips", "year").show(20, truncate=False)

    spark.stop()

if __name__ == "__main__":
    main()
