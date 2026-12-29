# ETL Pipeline $ Library import
import os
import shutil
from pyspark.sql import SparkSession
from pyspark.sql import functions as f

def run_etl():
    # Start Spark Session
    spark = (
        SparkSession.builder
        .appName("India_Flight_Delay_ETL")
        .master("local[*]")
        .getOrCreate()
    )

    # Define dynamic paths 
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(base_dir, "data", "raw", "flight_data.csv")
    processed_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    # Extract csv data into spark DataFrame
    df = spark.read.csv(raw_path, header=True, inferSchema=True)
    df_clean = df.dropDuplicates()

    # feature Engineering
    df_processed = (
        df_clean
        .withColumn("Route", f.concat_ws(" -> ", f.col("Origin_Airport"), f.col("Destination_Airport")))
        .withColumn(
            "Time_of_Day",
            f.when((f.col("Scheduled_Departure_Hour") >= 5) & (f.col("Scheduled_Departure_Hour") < 12), "Morning")
             .when((f.col("Scheduled_Departure_Hour") >= 12) & (f.col("Scheduled_Departure_Hour") < 17), "Afternoon")
             .when((f.col("Scheduled_Departure_Hour") >= 17) & (f.col("Scheduled_Departure_Hour") < 21), "Evening")
             .otherwise("Night")
        )
        .withColumn("Is_Delayed", f.when(f.col("Departure_Delay") > 15, 1).otherwise(0))
    )

    # delete oid output and save clean data as parquet
    output_file = os.path.join(processed_dir, "flights_processed.parquet")
    if os.path.isdir(output_file):
        shutil.rmtree(output_file)
    elif os.path.exists(output_file):
        os.remove(output_file)

    df_processed.toPandas().to_parquet(output_file, index=False)
    print(f"ETL Complete! Saved {df_processed.count()} rows to {output_file}")
    spark.stop()

# run ETL pipline
if __name__ == "__main__":
    run_etl()
