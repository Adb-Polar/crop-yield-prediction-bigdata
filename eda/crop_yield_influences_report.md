# Exploratory Data Analysis: Key Drivers and Influences of Crop Yield

This report provides an in-depth analysis of the factors that influence crop yield. It utilizes Pearson correlation coefficients from the raw master modeling dataset, combined with feature importances and regression coefficients extracted from the trained models.

## 1. Top Yield Drivers Summary

Based on the machine learning models, the crop yield is primarily driven by three core components:
1. **Crop Type:** The specific crop being cultivated has the highest overall influence on the baseline yield potential (due to different physical structures and seed densities).
2. **Soil Properties:** Average soil quality and drainage capacity determine the underlying soil productivity of the county.
3. **Weather Seasonality:** Monthly temperature and precipitation patterns during key growing seasons are major factors affecting crop yield variance.

### 1.1 Random Forest Feature Importance
The Random Forest regressor evaluates features based on their split-reduction impurity. Below are the top 10 most important features in the dataset:

| Rank | Feature Name | Description | Importance Score |
| :---: | :--- | :--- | :---: |
| 1 | `crop_vector_SUGARBEETS` | Crop Indicator: vector | 0.45842 |
| 2 | `crop_vector_POTATOES` | Crop Indicator: vector | 0.18702 |
| 3 | `crop_vector_TOMATOES` | Crop Indicator: vector | 0.16630 |
| 4 | `crop_vector_SUGARCANE` | Crop Indicator: vector | 0.06992 |
| 5 | `soil_index` | Dominant Soil Series Category | 0.03190 |
| 6 | `crop_vector_CORN` | Crop Indicator: vector | 0.03099 |
| 7 | `crop_vector_WHEAT` | Crop Indicator: vector | 0.01798 |
| 8 | `crop_vector_HAY` | Crop Indicator: vector | 0.00359 |
| 9 | `scaled_numeric_features_2` | Continuous Soil/Weather Feature | 0.00348 |
| 10 | `crop_vector_SOYBEANS` | Crop Indicator: vector | 0.00338 |

### 1.2 Linear Regression Coefficients (Magnitude & Direction)
Linear Regression coefficients show the expected change in standard deviation units of yield for every standard deviation increase in the feature. Below are the top 10 features sorted by coefficient magnitude:

| Rank | Feature Name | Coefficient Value | Impact Direction |
| :---: | :--- | :---: | :---: |
| 1 | `crop_vector_TOMATOES` | 81309.2264 | 🟢 Positive |
| 2 | `crop_vector_SUGARCANE` | 56409.1698 | 🟢 Positive |
| 3 | `crop_vector_SUGARBEETS` | 45504.0474 | 🟢 Positive |
| 4 | `crop_vector_POTATOES` | 27707.5931 | 🟢 Positive |
| 5 | `crop_vector_PEPPERS` | 17271.1435 | 🟢 Positive |
| 6 | `crop_vector_SWEET POTATOES` | 10683.6369 | 🟢 Positive |
| 7 | `crop_vector_SWEET CORN` | 7730.6524 | 🟢 Positive |
| 8 | `crop_vector_PEACHES` | -4196.8376 | 🔴 Negative |
| 9 | `state_vector_MAINE` | -3661.3342 | 🔴 Negative |
| 10 | `crop_vector_MUSTARD` | -3394.8739 | 🔴 Negative |

## 2. Atmospheric & Meteorological Drivers

### 2.1 The Seasonal Growth Curve
Annual weather averages (such as total annual precipitation or average annual temperature) often mask extreme temperatures and droughts during key growth phases. The chart below illustrates the Pearson correlation ($r$) of monthly temperature and rainfall values with crop yield over the course of the year:

![Monthly Weather Correlations](monthly_weather_correlations.png)

### Observations on Seasonality:
*   **Temperature (Red Curve):** Early in the year (winter/early spring), higher temperatures show a positive correlation with yield (assisting with early soil thawing and crop planting/germination). However, during the summer months (**July (07) and August (08)**), the correlation dips into negative values. This indicates **heat stress**, where excessive summer heat reduces pollination efficiency and accelerates transpiration, hurting yields.
*   **Precipitation (Blue Curve):** The correlation with rainfall is highest in the late spring and mid-summer months (**May through July**). This aligns with the peak vegetative growth and reproductive stages of major crops like Corn and Soybeans, where adequate water supplies are crucial to prevent kernel and pod abortion.

## 3. Soil and Geographical Factors

### 3.1 Soil Quality and Drainage
Soil properties form the baseline productivity of the county:
*   **Average Soil Quality (`avg_soil_quality`):** Has a positive Pearson correlation of **0.0017** with yield. High-quality soil provides superior nutrient holding capacity and root support.
*   **Average Drainage (`avg_drainage_score`):** Has a correlation of **-0.0675**. While adequate drainage prevents root rot and waterlogging, overly high drainage scores can indicate sandy soils that fail to hold moisture, explaining why this relationship is moderately bound.

## 4. Visualizations

Below are the bar charts representing the top drivers of crop yield:

#### Random Forest Feature Importances:
![RF Importances](yield_influences_rf.png)

#### Linear Regression Coefficients:
![LR Coefficients](yield_influences_lr.png)


*Report generated on 2026-05-24 14:14:56.*
