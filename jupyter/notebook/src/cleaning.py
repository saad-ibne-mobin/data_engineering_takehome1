"""
Data cleaning module for NYC Jobs dataset.
Handles type casting, null handling, and deduplication.
"""

from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, trim, when, length, to_date, 
    row_number, regexp_replace, upper
)
from pyspark.sql.window import Window
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def normalize_strings(df: DataFrame, columns: list) -> DataFrame:
    """
    Normalize string columns: trim whitespace and convert empty strings to null.
    
    Args:
        df: Input DataFrame
        columns: List of column names to normalize
    
    Returns:
        DataFrame: DataFrame with normalized string columns
    
    Example:
        >>> df = normalize_strings(df, ['Agency', 'Job Category'])
    """
    for column in columns:
        if column in df.columns:
            df = df.withColumn(
                column,
                when(length(trim(col(column))) == 0, None)
                .otherwise(trim(col(column)))
            )
    
    return df


def cast_numeric_columns(df: DataFrame) -> DataFrame:
    """
    Cast numeric columns from string to appropriate numeric types.
    
    Args:
        df: Input DataFrame with string columns
    
    Returns:
        DataFrame: DataFrame with casted numeric columns
    
    Example:
        >>> df = cast_numeric_columns(df)
        >>> df.schema['Salary Range From'].dataType
        DoubleType
    """
    logger.info("Casting numeric columns...")
    
    # Remove non-numeric characters and cast
    df = df.withColumn(
        "Salary Range From",
        regexp_replace(col("Salary Range From"), "[^0-9.]", "").cast("double")
    ).withColumn(
        "Salary Range To",
        regexp_replace(col("Salary Range To"), "[^0-9.]", "").cast("double")
    ).withColumn(
        "# Of Positions",
        regexp_replace(col("# Of Positions"), "[^0-9]", "").cast("int")
    )
    
    return df


def cast_date_columns(df: DataFrame) -> DataFrame:
    """
    Cast date columns from string to date type.
    
    Args:
        df: Input DataFrame with string date columns
    
    Returns:
        DataFrame: DataFrame with properly typed date columns
    
    Example:
        >>> df = cast_date_columns(df)
    """
    logger.info("Casting date columns...")
    
    date_columns = ["Posting Date", "Post Until", "Posting Updated", "Process Date"]
    
    for date_col in date_columns:
        if date_col in df.columns:
            df = df.withColumn(
                date_col,
                to_date(col(date_col), "yyyy-MM-dd'T'HH:mm:ss.SSS")
            )
    
    return df


def deduplicate_records(df: DataFrame) -> DataFrame:
    """
    Remove duplicate records based on (Job ID, Posting Type, Posting Date).
    Keep the record with the latest Posting Updated timestamp.
    
    Args:
        df: Input DataFrame potentially containing duplicates
    
    Returns:
        DataFrame: Deduplicated DataFrame
    
    Example:
        >>> df = deduplicate_records(df)
        >>> # Records with same Job ID, Posting Type, Posting Date reduced to 1
    """
    logger.info("Deduplicating records...")
    
    initial_count = df.count()
    
    # Define window partitioned by unique key, ordered by Posting Updated descending
    window_spec = Window.partitionBy(
        "Job ID", "Posting Type", "Posting Date"
    ).orderBy(col("Posting Updated").desc_nulls_last())
    
    # Add row number and keep only first record
    df = df.withColumn("row_num", row_number().over(window_spec)) \
           .filter(col("row_num") == 1) \
           .drop("row_num")
    
    final_count = df.count()
    duplicates_removed = initial_count - final_count
    
    logger.info(f"Removed {duplicates_removed} duplicate records ({final_count} remaining)")
    
    return df


def normalize_categories(df: DataFrame) -> DataFrame:
    """
    Normalize categorical columns (uppercase, trim).
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame: DataFrame with normalized categories
    """
    logger.info("Normalizing categorical columns...")
    
    categorical_cols = ["Agency", "Job Category", "Posting Type", "Salary Frequency"]
    
    for col_name in categorical_cols:
        if col_name in df.columns:
            df = df.withColumn(
                col_name,
                upper(trim(col(col_name)))
            )
    
    return df


def clean_nyc_jobs(df: DataFrame) -> DataFrame:
    """
    Complete cleaning pipeline for NYC Jobs data.
    
    Steps:
    1. Normalize string columns
    2. Cast numeric columns
    3. Cast date columns
    4. Normalize categorical columns
    5. Deduplicate records
    
    Args:
        df: Raw DataFrame from ingestion
    
    Returns:
        DataFrame: Cleaned DataFrame ready for feature engineering
    
    Example:
        >>> raw_df = read_nyc_jobs_csv(spark, "nyc-jobs.csv")
        >>> clean_df = clean_nyc_jobs(raw_df)
    """
    logger.info("Starting data cleaning pipeline...")
    
    # Get all string columns for normalization
    string_cols = [
        field.name for field in df.schema.fields 
        if str(field.dataType) == "StringType()"
    ]
    
    # Apply cleaning steps in sequence
    df = normalize_strings(df, string_cols)
    df = cast_numeric_columns(df)
    df = cast_date_columns(df)
    df = normalize_categories(df)
    df = deduplicate_records(df)
    
    logger.info("Data cleaning completed successfully")
    
    return df


def get_data_quality_summary(df: DataFrame) -> dict:
    """
    Generate data quality summary statistics.
    
    Args:
        df: Cleaned DataFrame
    
    Returns:
        dict: Summary statistics including null counts, distinct values
    
    Example:
        >>> summary = get_data_quality_summary(df)
        >>> print(summary['total_records'])
    """
    from pyspark.sql.functions import count, countDistinct, isnan
    
    total_records = df.count()
    
    # Calculate null percentages for key columns
    key_columns = [
        "Job ID", "Agency", "Job Category", 
        "Salary Range From", "Salary Range To", "Salary Frequency",
        "Posting Date"
    ]
    
    null_stats = {}
    for col_name in key_columns:
        if col_name in df.columns:
            null_count = df.filter(col(col_name).isNull()).count()
            null_stats[col_name] = {
                "null_count": null_count,
                "null_percentage": round(null_count / total_records * 100, 2) if total_records > 0 else 0
            }
    
    # Distinct value counts for categorical columns
    distinct_stats = {}
    categorical_cols = ["Agency", "Job Category", "Posting Type", "Salary Frequency"]
    for col_name in categorical_cols:
        if col_name in df.columns:
            distinct_stats[col_name] = df.select(col_name).distinct().count()
    
    summary = {
        "total_records": total_records,
        "null_statistics": null_stats,
        "distinct_values": distinct_stats
    }
    
    logger.info(f"Data Quality Summary: {total_records} records")
    
    return summary
