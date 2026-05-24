#!/usr/bin/env python3
import os
import geopandas as gpd
import pandas as pd

def main():
    shp_path = "raw_data/tl_2025_us_county/tl_2025_us_county.shp"
    output_dir = "raw_data"
    
    # Define outputs
    parquet_out = os.path.join(output_dir, "us_counties_wkt.parquet")
    geojson_out = os.path.join(output_dir, "us_counties.json")
    
    print(f"Reading shapefile from {shp_path}...")
    gdf = gpd.read_file(shp_path)
    
    print("Normalizing coordinate system to EPSG:4269 (standard lat/lon)...")
    if gdf.crs != "EPSG:4269":
        gdf = gdf.to_crs("EPSG:4269")
        
    print(f"Creating Parquet format with WKT geometry at {parquet_out}...")
    # Convert shapely geometry objects to Well-Known Text (WKT) strings
    gdf_wkt = gdf.copy()
    gdf_wkt["geometry_wkt"] = gdf_wkt["geometry"].apply(lambda g: g.wkt if g is not None else None)
    
    # Drop the GeoDataFrame geometry object column to save as standard Parquet
    df_parquet = pd.DataFrame(gdf_wkt.drop(columns=["geometry"]))
    df_parquet.to_parquet(parquet_out, index=False)
    print(f"Successfully wrote Parquet. Size: {os.path.getsize(parquet_out) / (1024*1024):.2f} MB")
    
    print(f"Creating GeoJSON format at {geojson_out}...")
    gdf.to_file(geojson_out, driver="GeoJSON")
    print(f"Successfully wrote GeoJSON. Size: {os.path.getsize(geojson_out) / (1024*1024):.2f} MB")
    
    print("\nAll formats created successfully and are accessible to Spark!")

if __name__ == "__main__":
    main()
