from pyspark.sql.types import *

weather_county_yearly_schema = StructType(
    [
        StructField("fips", StringType(), True),
        StructField("year", IntegerType(), True),
        StructField("avg_tmax", DoubleType(), True),
        StructField("avg_tmin", DoubleType(), True),
        StructField("avg_tavg", DoubleType(), True),
        StructField("total_prcp", DoubleType(), True),
    ]
)
