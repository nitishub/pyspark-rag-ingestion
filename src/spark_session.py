from pyspark.sql import SparkSession


def get_spark_session(app_name: str = "pyspark-rag-ingestion") -> SparkSession:
    """Create and return a local SparkSession configured for RAG ingestion."""
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")  # Use all available CPU cores on your Mac
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")  # Fast Spark <-> Pandas transfer
        .config("spark.driver.memory", "4g")  # Prevent out-of-memory errors when loading models later
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")  # Hide noisy INFO logs
    return spark