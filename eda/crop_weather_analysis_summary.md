# Crop Yield vs. Weather Factors: Correlation & EDA Summary

This report summarizes the correlation analysis between crop yield (`yield_lb_acre`) and key weather factors across all 31 crops available in the master dataset.

## Weather Factors Key
- **Avg Max Temp (`avg_tmax`):** Annual average of daily maximum temperatures.
- **Avg Min Temp (`avg_tmin`):** Annual average of daily minimum temperatures.
- **Avg Temp (`avg_tavg`):** Annual average temperature.
- **Precipitation (`total_prcp`):** Total annual precipitation.

## Summary Correlation Table
The table below is sorted by the absolute value of the Pearson correlation coefficient between crop yield and **Average Temperature (`avg_tavg`)**.

| Crop | Total Records | Corr with Max Temp | Corr with Min Temp | Corr with Avg Temp | Corr with Precipitation | Dashboard Link |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SUGARCANE** | 622 | 0.7190 | 0.6368 | 0.7052 | 0.3361 | [View Dashboard](crop_weather_analysis/sugarcane_weather_analysis.png) |
| **TOMATOES** | 524 | 0.7105 | 0.6110 | 0.6845 | 0.3233 | [View Dashboard](crop_weather_analysis/tomatoes_weather_analysis.png) |
| **RYE** | 1,927 | -0.5297 | -0.4946 | -0.5163 | -0.1438 | [View Dashboard](crop_weather_analysis/rye_weather_analysis.png) |
| **PEPPERS** | 32 | -0.4173 | 0.0693 | -0.3789 | -0.3457 | [View Dashboard](crop_weather_analysis/peppers_weather_analysis.png) |
| **PEAS** | 1,566 | 0.0861 | 0.5114 | 0.3472 | 0.0088 | [View Dashboard](crop_weather_analysis/peas_weather_analysis.png) |
| **SUGARBEETS** | 4,482 | 0.3252 | 0.3006 | 0.3226 | 0.0488 | [View Dashboard](crop_weather_analysis/sugarbeets_weather_analysis.png) |
| **SWEET POTATOES** | 474 | 0.2758 | 0.3196 | 0.3073 | 0.0993 | [View Dashboard](crop_weather_analysis/sweet_potatoes_weather_analysis.png) |
| **SOYBEANS** | 48,140 | -0.3190 | -0.2714 | -0.3013 | 0.1455 | [View Dashboard](crop_weather_analysis/soybeans_weather_analysis.png) |
| **RICE** | 2,818 | -0.2028 | -0.3513 | -0.2939 | 0.1629 | [View Dashboard](crop_weather_analysis/rice_weather_analysis.png) |
| **PECANS** | 88 | 0.3390 | 0.1695 | 0.2880 | -0.0639 | [View Dashboard](crop_weather_analysis/pecans_weather_analysis.png) |
| **CHICKPEAS** | 1,009 | 0.2682 | 0.2526 | 0.2641 | -0.0273 | [View Dashboard](crop_weather_analysis/chickpeas_weather_analysis.png) |
| **POTATOES** | 4,604 | -0.1789 | -0.2917 | -0.2411 | 0.1802 | [View Dashboard](crop_weather_analysis/potatoes_weather_analysis.png) |
| **FLAXSEED** | 856 | -0.2492 | -0.1518 | -0.2179 | 0.0435 | [View Dashboard](crop_weather_analysis/flaxseed_weather_analysis.png) |
| **TOBACCO** | 7,514 | 0.1847 | 0.2231 | 0.2107 | 0.0262 | [View Dashboard](crop_weather_analysis/tobacco_weather_analysis.png) |
| **OATS** | 31,595 | -0.2318 | -0.1555 | -0.1988 | 0.0083 | [View Dashboard](crop_weather_analysis/oats_weather_analysis.png) |
| **HAY & HAYLAGE** | 2,589 | 0.1183 | 0.2298 | 0.1823 | -0.1439 | [View Dashboard](crop_weather_analysis/hay_haylage_weather_analysis.png) |
| **CORN** | 69,925 | -0.1727 | -0.1411 | -0.1614 | 0.0118 | [View Dashboard](crop_weather_analysis/corn_weather_analysis.png) |
| **CANOLA** | 1,025 | -0.2166 | -0.0369 | -0.1436 | 0.1611 | [View Dashboard](crop_weather_analysis/canola_weather_analysis.png) |
| **SUNFLOWER** | 7,650 | -0.1737 | -0.0914 | -0.1420 | -0.0041 | [View Dashboard](crop_weather_analysis/sunflower_weather_analysis.png) |
| **HAY** | 160,486 | 0.1245 | 0.1396 | 0.1374 | -0.0309 | [View Dashboard](crop_weather_analysis/hay_weather_analysis.png) |
| **BEANS** | 16,759 | 0.1529 | 0.1157 | 0.1368 | 0.0460 | [View Dashboard](crop_weather_analysis/beans_weather_analysis.png) |
| **SAFFLOWER** | 102 | -0.1803 | -0.0592 | -0.1258 | -0.0428 | [View Dashboard](crop_weather_analysis/safflower_weather_analysis.png) |
| **SWEET CORN** | 804 | 0.2525 | -0.0171 | 0.1246 | -0.0203 | [View Dashboard](crop_weather_analysis/sweet_corn_weather_analysis.png) |
| **LENTILS** | 324 | -0.1412 | -0.0204 | -0.1000 | -0.0077 | [View Dashboard](crop_weather_analysis/lentils_weather_analysis.png) |
| **SORGHUM** | 21,543 | -0.1380 | 0.0024 | -0.0665 | 0.0350 | [View Dashboard](crop_weather_analysis/sorghum_weather_analysis.png) |
| **PEANUTS** | 4,672 | 0.0191 | 0.0624 | 0.0456 | 0.1598 | [View Dashboard](crop_weather_analysis/peanuts_weather_analysis.png) |
| **MUSTARD** | 49 | -0.1155 | 0.0280 | -0.0450 | 0.0176 | [View Dashboard](crop_weather_analysis/mustard_weather_analysis.png) |
| **BARLEY** | 32,381 | -0.0626 | -0.0164 | -0.0410 | 0.0864 | [View Dashboard](crop_weather_analysis/barley_weather_analysis.png) |
| **WHEAT** | 189,080 | -0.0332 | 0.0797 | 0.0226 | 0.1213 | [View Dashboard](crop_weather_analysis/wheat_weather_analysis.png) |
| **COTTON** | 18,058 | -0.0053 | 0.0048 | 0.0003 | 0.1495 | [View Dashboard](crop_weather_analysis/cotton_weather_analysis.png) |
| **PEACHES** | 243 | nan | nan | nan | nan | [View Dashboard](crop_weather_analysis/peaches_weather_analysis.png) |


## Key Observations & Analysis

### Top 5 Most Temperature-Sensitive Crops (by |r| for Avg Temp)
- **SUGARCANE** (r = 0.7052, positive correlation)
- **TOMATOES** (r = 0.6845, positive correlation)
- **RYE** (r = -0.5163, negative correlation)
- **PEPPERS** (r = -0.3789, negative correlation)
- **PEAS** (r = 0.3472, positive correlation)

### Top 5 Most Precipitation-Sensitive Crops (by |r| for Precip)
- **PEPPERS** (r = -0.3457, negative correlation)
- **SUGARCANE** (r = 0.3361, positive correlation)
- **TOMATOES** (r = 0.3233, positive correlation)
- **POTATOES** (r = 0.1802, positive correlation)
- **RICE** (r = 0.1629, positive correlation)


*Report automatically generated by `generate_crop_weather_eda.py` on 2026-05-23.*
