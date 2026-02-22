"""
Data ingestion module for NYC Jobs dataset.
Handles robust CSV reading with multiline support.
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType, StructField, StringType
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_schema() -> StructType:
    """
    Define explicit schema for NYC Jobs CSV.
    All fields as StringType initially - will cast in cleaning phase.
    
    Returns:
        StructType: Schema definition for the dataset
    """
    return StructType([
        StructField("Job ID", StringType(), True),
        StructField("Agency", StringType(), True),
        StructField("Posting Type", StringType(), True),
        StructField("# Of Positions", StringType(), True),
        StructField("Business Title", StringType(), True),
        StructField("Civil Service Title", StringType(), True),
        StructField("Title Code No", StringType(), True),
        StructField("Level", StringType(), True),
        StructField("Job Category", StringType(), True),
        StructField("Full-Time/Part-Time indicator", StringType(), True),
        StructField("Salary Range From", StringType(), True),
        StructField("Salary Range To", StringType(), True),
        StructField("Salary Frequency", StringType(), True),
        StructField("Work Location", StringType(), True),
        StructField("Division/Work Unit", StringType(), True),
        StructField("Job Description", StringType(), True),
        StructField("Minimum Qual Requirements", StringType(), True),
        StructField("Preferred Skills", StringType(), True),
        StructField("Additional Information", StringType(), True),
        StructField("To Apply", StringType(), True),
        StructField("Hours/Shift", StringType(), True),
        StructField("Work Location 1", StringType(), True),
        StructField("Recruitment Contact", StringType(), True),
        StructField("Residency Requirement", StringType(), True),
        StructField("Posting Date", StringType(), True),
        StructField("Post Until", StringType(), True),
        StructField("Posting Updated", StringType(), True),
        StructField("Process Date", StringType(), True),
    ])


def read_nyc_jobs_csv(spark: SparkSession, file_path: str, use_schema: bool = True) -> DataFrame:
    """
    Read NYC Jobs CSV file with robust multiline and quote handling.
    
    Args:
        spark: Active SparkSession
        file_path: Path to CSV file
        use_schema: Whether to use explicit schema (default: True)
    
    Returns:
        DataFrame: Raw data with string types
    
    Example:
        >>> spark = SparkSession.builder.appName("test").getOrCreate()
        >>> df = read_nyc_jobs_csv(spark, "nyc-jobs.csv")
        >>> df.count()
    """
    logger.info(f"Reading CSV from: {file_path}")
    
    reader = spark.read.format("csv") \
        .option("header", True) \
        .option("multiLine", True) \
        .option("quote", '"') \
        .option("escape", '"') \
        .option("encoding", "UTF-8") \
        .option("ignoreLeadingWhiteSpace", True) \
        .option("ignoreTrailingWhiteSpace", True)
    
    if use_schema:
        schema = get_schema()
        reader = reader.schema(schema)
    else:
        reader = reader.option("inferSchema", False)
    
    df = reader.load(file_path)
    
    logger.info(f"Successfully read {df.count()} records")
    logger.info(f"Schema: {len(df.columns)} columns")
    
    return df


def read_csv_simple(spark: SparkSession, file_path: str) -> DataFrame:
    """
    Simple CSV reader for testing purposes (header only, infer schema off).
    
    Args:
        spark: Active SparkSession
        file_path: Path to CSV file
    
    Returns:
        DataFrame: Raw data
    """
    return spark.read.csv(file_path, header=True)
