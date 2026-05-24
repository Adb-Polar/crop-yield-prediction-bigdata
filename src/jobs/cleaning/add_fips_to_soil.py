from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

spark = (
    SparkSession.builder.appName("AddFipsToSoil")
    .config("spark.driver.memory", "6g")
    .config("spark.executor.memory", "6g")
    .config("spark.sql.shuffle.partitions", "8")
    .master("local[3]")
    .getOrCreate()
)

soil_clean_path = "cleaned_data/soil_clean_parquet"
soil_clean_df = spark.read.parquet(soil_clean_path)

fip_crosswalk_path = "raw_data/fip_crosswalk.txt"
crosswalk_df = spark.read.csv(fip_crosswalk_path, sep="|", header=True, inferSchema=True)

# Clean up column names and values
for col_name in crosswalk_df.columns:
    crosswalk_df = crosswalk_df.withColumn(col_name, F.regexp_replace(F.col(col_name), '"', ''))

# state fips mapping from abbreviation (including US territories)
states_abb = {
    'AL': '01', 'AK': '02', 'AZ': '04', 'AR': '05', 'CA': '06', 'CO': '08', 'CT': '09', 'DE': '10', 'DC': '11',
    'FL': '12', 'GA': '13', 'HI': '15', 'ID': '16', 'IL': '17', 'IN': '18', 'IA': '19', 'KS': '20', 'KY': '21',
    'LA': '22', 'ME': '23', 'MD': '24', 'MA': '25', 'MI': '26', 'MN': '27', 'MS': '28', 'MO': '29', 'MT': '30',
    'NE': '31', 'NV': '32', 'NH': '33', 'NJ': '34', 'NM': '35', 'NY': '36', 'NC': '37', 'ND': '38', 'OH': '39',
    'OK': '40', 'OR': '41', 'PA': '42', 'RI': '44', 'SC': '45', 'SD': '46', 'TN': '47', 'TX': '48', 'UT': '49',
    'VT': '50', 'VA': '51', 'WA': '53', 'WV': '54', 'WI': '55', 'WY': '56', 'PR': '72', 'VI': '78', 'GU': '66',
    'AS': '60', 'MP': '69'
}

mapping_expr = F.create_map([F.lit(x) for i in states_abb.items() for x in i])

# Extract state abbreviation from state_alpha (first 2 chars)
crosswalk_df = crosswalk_df.withColumn("state_abbr", F.substring(F.col("state_alpha"), 1, 2))
crosswalk_df = crosswalk_df.withColumn("state_fips", mapping_expr[F.col("state_abbr")])

# Extract the real 3-digit county FIPS code from the last 3 characters of state_alpha
# (county_fips_3digit in the file is actually the numeric part of the areasymbol, not the real FIPS)
crosswalk_df = crosswalk_df.withColumn("county_fips_real", F.substring(F.col("state_alpha"), -3, 3))

# Concat state FIPS and real county FIPS to get the correct 5-digit FIPS code
crosswalk_df = crosswalk_df.withColumn(
    "FIPS_5_digit",
    F.concat(F.col("state_fips"), F.col("county_fips_real"))
)

soil_clean_with_fips_df = soil_clean_df.join(
    crosswalk_df,
    soil_clean_df.FIPS == crosswalk_df.areasymbol,
    "left"
)

soil_clean_with_fips_df.select("FIPS", "state", "FIPS_5_digit", "state_abbr", "state_fips", "county_fips_real").show()

output_path = "cleaned_data/soil_with_fips_parquet"
soil_clean_with_fips_df.write.mode("overwrite").parquet(output_path)

