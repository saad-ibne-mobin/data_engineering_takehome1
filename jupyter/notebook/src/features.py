"""
Feature engineering module for NYC Jobs dataset.
Implemented below feature engineering techniques:
1. Annualized salary calculation
2. Temporal features (year, month)
3. Degree level extraction
4. Skill tokenization
"""

from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, when, year, month, datediff, 
    regexp_extract, lower, split, explode,
    trim, array_distinct, size, coalesce, lit, length, udf
)
from pyspark.sql.types import ArrayType, StringType
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_annualized_salary(df: DataFrame) -> DataFrame:
    """
    Feature Engineering #1: Calculate annualized salary from different frequencies.
    
    Conversion factors:
    - Annual: 1.0
    - Hourly: 2080 hours/year (40 hrs/week × 52 weeks)
    - Daily: 260 working days/year
    - Other frequencies: treated as null
    
    Args:
        df: DataFrame with Salary Range From/To and Salary Frequency
    
    Returns:
        DataFrame: Original df with added annualized_salary_from and annualized_salary_to columns
    
    Example:
        >>> df = calculate_annualized_salary(df)
        >>> df.select('Salary Frequency', 'Salary Range From', 'annualized_salary_from').show()
    """
    logger.info("Calculating annualized salaries...")
    
    # Define conversion factors
    HOURLY_TO_ANNUAL = 2080  # 40 hours/week × 52 weeks
    DAILY_TO_ANNUAL = 260     # 5 days/week × 52 weeks
    
    df = df.withColumn(
        "annualized_salary_from",
        when(col("Salary Frequency") == "ANNUAL", col("Salary Range From"))
        .when(col("Salary Frequency") == "HOURLY", col("Salary Range From") * HOURLY_TO_ANNUAL)
        .when(col("Salary Frequency") == "DAILY", col("Salary Range From") * DAILY_TO_ANNUAL)
        .otherwise(None)
    ).withColumn(
        "annualized_salary_to",
        when(col("Salary Frequency") == "ANNUAL", col("Salary Range To"))
        .when(col("Salary Frequency") == "HOURLY", col("Salary Range To") * HOURLY_TO_ANNUAL)
        .when(col("Salary Frequency") == "DAILY", col("Salary Range To") * DAILY_TO_ANNUAL)
        .otherwise(None)
    ).withColumn(
        "annualized_salary_avg",
        (col("annualized_salary_from") + col("annualized_salary_to")) / 2
    )
    
    logger.info("Annualized salary columns created")
    
    return df


def extract_temporal_features(df: DataFrame) -> DataFrame:
    """
    Feature Engineering #2: Extract temporal features from Posting Date.
    
    Features:
    - posting_year: Year of posting
    - posting_month: Month of posting
    - days_until_deadline: Days between posting and post until date
    
    Args:
        df: DataFrame with Posting Date and Post Until columns
    
    Returns:
        DataFrame: Original df with added temporal feature columns
    
    Example:
        >>> df = extract_temporal_features(df)
        >>> df.select('Posting Date', 'posting_year', 'posting_month').show()
    """
    logger.info("Extracting temporal features...")
    
    df = df.withColumn(
        "posting_year",
        year(col("Posting Date"))
    ).withColumn(
        "posting_month",
        month(col("Posting Date"))
    ).withColumn(
        "days_until_deadline",
        datediff(col("Post Until"), col("Posting Date"))
    )
    
    logger.info("Temporal features extracted")
    
    return df


def extract_degree_level(df: DataFrame) -> DataFrame:
    """
    Feature Engineering #3: Extract education degree level from Minimum Qual Requirements.
    
    Degree hierarchy (ordinal):
    - High School / GED: 1
    - Associate: 2
    - Bachelor / Baccalaureate: 3
    - Master: 4
    - Doctorate / PhD: 5
    - Not Specified: 0
    
    Args:
        df: DataFrame with Minimum Qual Requirements column
    
    Returns:
        DataFrame: Original df with added degree_level (ordinal) and degree_name columns
    
    Example:
        >>> df = extract_degree_level(df)
        >>> df.select('Minimum Qual Requirements', 'degree_name', 'degree_level').show()
    """
    logger.info("Extracting degree level from requirements...")
    
    # Convert to lowercase for case-insensitive matching
    df = df.withColumn(
        "req_text_lower",
        lower(col("Minimum Qual Requirements"))
    )
    
    # Extract degree name and level using cascading when conditions
    df = df.withColumn(
        "degree_name",
        when(col("req_text_lower").contains("doctorate") | 
             col("req_text_lower").contains("ph.d") | 
             col("req_text_lower").contains("phd"), "Doctorate")
        .when(col("req_text_lower").contains("master"), "Master")
        .when(col("req_text_lower").contains("baccalaureate") | 
              col("req_text_lower").contains("bachelor"), "Bachelor")
        .when(col("req_text_lower").contains("associate"), "Associate")
        .when(col("req_text_lower").contains("high school") | 
              col("req_text_lower").contains("ged") |
              col("req_text_lower").contains("diploma"), "High School")
        .otherwise("Not Specified")
    ).withColumn(
        "degree_level",
        when(col("degree_name") == "Doctorate", 5)
        .when(col("degree_name") == "Master", 4)
        .when(col("degree_name") == "Bachelor", 3)
        .when(col("degree_name") == "Associate", 2)
        .when(col("degree_name") == "High School", 1)
        .otherwise(0)
    ).drop("req_text_lower")
    
    # Log distribution
    degree_dist = df.groupBy("degree_name").count().collect()
    logger.info(f"Degree distribution: {degree_dist}")
    
    return df


def tokenize_skills(df: DataFrame) -> DataFrame:
    """
    Feature Engineering #4: Tokenize skills from Preferred Skills field.
    
    Creates an array of cleaned skill tokens for later analysis.
    Preprocessing:
    - Lowercase
    - Split on common delimiters
    - Remove short tokens (< 3 chars)
    - Trim whitespace
    
    Args:
        df: DataFrame with Preferred Skills column
    
    Returns:
        DataFrame: Original df with added skills_array column
    
    Example:
        >>> df = tokenize_skills(df)
        >>> df.select('Preferred Skills', 'skills_array').show(truncate=False)
    """
    logger.info("Tokenizing skills...")
    
    def filter_skills(skills_list):
        if skills_list is None:
            return []
        return [s.strip() for s in skills_list if s and len(s.strip()) >= 3]
    
    filter_skills_udf = udf(filter_skills, ArrayType(StringType()))
    
    # Clean and tokenize
    df = df.withColumn(
        "skills_cleaned",
        lower(trim(col("Preferred Skills")))
    )
    
    # Split on multiple delimiters: comma, semicolon, bullet points, newlines
    df = df.withColumn(
        "skills_array",
        split(col("skills_cleaned"), "[,;•\n]+")
    )
    
    # Clean each token: trim and filter out short/empty tokens
    df = df.withColumn(
        "skills_array",
        filter_skills_udf(col("skills_array"))
    )
    
    # Remove duplicates within the array
    df = df.withColumn(
        "skills_array",
        array_distinct(col("skills_array"))
    ).withColumn(
        "skills_count",
        size(col("skills_array"))
    ).drop("skills_cleaned")
    
    logger.info("Skills tokenization completed")
    
    return df


def add_all_features(df: DataFrame) -> DataFrame:
    """
    Apply all feature engineering transformations in sequence.
    
    Args:
        df: Cleaned DataFrame
    
    Returns:
        DataFrame: DataFrame with all engineered features
    
    Example:
        >>> df = add_all_features(cleaned_df)
    """
    logger.info("Applying all feature engineering transformations...")
    
    df = calculate_annualized_salary(df)
    df = extract_temporal_features(df)
    df = extract_degree_level(df)
    df = tokenize_skills(df)
    
    logger.info("All feature engineering completed successfully")
    
    return df


def get_feature_summary(df: DataFrame) -> dict:
    """
    Get summary statistics of engineered features.
    
    Args:
        df: DataFrame with engineered features
    
    Returns:
        dict: Summary statistics
    """
    from pyspark.sql.functions import avg, min, max, stddev, count
    
    # Salary statistics
    salary_stats = df.select(
        avg("annualized_salary_avg").alias("avg_salary"),
        min("annualized_salary_avg").alias("min_salary"),
        max("annualized_salary_avg").alias("max_salary"),
        stddev("annualized_salary_avg").alias("stddev_salary")
    ).first()
    
    # Year range
    year_range = df.select(
        min("posting_year").alias("min_year"),
        max("posting_year").alias("max_year")
    ).first()
    
    # Degree distribution
    degree_dist = df.groupBy("degree_name").count().collect()
    
    summary = {
        "salary_statistics": {
            "average": salary_stats["avg_salary"],
            "min": salary_stats["min_salary"],
            "max": salary_stats["max_salary"],
            "stddev": salary_stats["stddev_salary"]
        },
        "temporal_range": {
            "min_year": year_range["min_year"],
            "max_year": year_range["max_year"]
        },
        "degree_distribution": {row["degree_name"]: row["count"] for row in degree_dist}
    }
    
    logger.info(f"Feature summary generated: {summary}")
    
    return summary
