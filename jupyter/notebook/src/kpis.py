from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, count, desc, avg, min, max,
    expr, explode, row_number,
    round as spark_round
)
from pyspark.sql.window import Window
from pyspark.sql.functions import to_date, lit
from datetime import datetime, timedelta


def normalize_schema(df: DataFrame) -> DataFrame:
    """
    Normalize DataFrame column names.

    Converts all column names to snake_case format by:
    - Stripping leading/trailing whitespace
    - Converting to lowercase
    - Replacing spaces, slashes, dashes, and dots with underscores

    Args:
        df (DataFrame): Input Spark DataFrame.

    Returns:
        DataFrame: DataFrame with normalized column names.
    """
    normalized_columns = [
        c.strip()
         .lower()
         .replace(" ", "_")
         .replace("/", "_")
         .replace("-", "_")
         .replace(".", "_")
        for c in df.columns
    ]
    return df.toDF(*normalized_columns)


# ==========================================================
# KPI 1 – Top Job Categories
# ==========================================================
def kpi1_top_job_categories(df: DataFrame, top_n: int = 10) -> DataFrame:
    """
    Compute the top job categories by number of postings.

    Filters out null job categories, groups by category,
    counts total postings, and returns the top N categories
    sorted by descending posting count.

    Args:
        df (DataFrame): Input DataFrame containing job postings.
        top_n (int, optional): Number of top categories to return.
                               Defaults to 10.

    Returns:
        DataFrame: Aggregated DataFrame with columns:
            - job_category
            - posting_count
    """
    return (
        df.filter(col("job_category").isNotNull())
          .groupBy("job_category")
          .agg(count("*").alias("posting_count"))
          .orderBy(desc("posting_count"))
          .limit(top_n)
    )


# ==========================================================
# KPI 2 – Salary Distribution by Category
# ==========================================================
def kpi2_salary_distribution_by_category(df: DataFrame) -> DataFrame:
    """
    Calculate salary distribution statistics per job category.

    Filters out invalid or missing salary values and computes:
    - Posting count
    - Minimum salary
    - 25th percentile (p25)
    - Median salary (p50)
    - 75th percentile (p75)
    - Maximum salary
    - Average salary

    Uses percentile_approx for scalable percentile computation.

    Args:
        df (DataFrame): Input DataFrame with salary information.

    Returns:
        DataFrame: Aggregated salary statistics per job_category,
                   ordered by descending median salary.
    """
    filtered = df.filter(
        (col("job_category").isNotNull()) &
        (col("annualized_salary_avg").isNotNull()) &
        (col("annualized_salary_avg") > 0)
    )

    return (
        filtered.groupBy("job_category")
        .agg(
            count("*").alias("posting_count"),
            spark_round(min("annualized_salary_avg"), 2).alias("min_salary"),
            spark_round(expr("percentile_approx(annualized_salary_avg, 0.25, 10000)"), 2).alias("p25"),
            spark_round(expr("percentile_approx(annualized_salary_avg, 0.5, 10000)"), 2).alias("median"),
            spark_round(expr("percentile_approx(annualized_salary_avg, 0.75, 10000)"), 2).alias("p75"),
            spark_round(max("annualized_salary_avg"), 2).alias("max_salary"),
            spark_round(avg("annualized_salary_avg"), 2).alias("avg_salary"),
        )
        .orderBy(desc("median"))
    )


# ==========================================================
# KPI 3 – Degree vs Salary Correlation
# ==========================================================
def kpi3_degree_salary_correlation(df: DataFrame) -> dict:
    """
    Analyze correlation between degree level and salary.

    Computes:
    - Pearson correlation between degree_level and annualized_salary_avg
    - Salary statistics grouped by degree name and level

    Filters out invalid or missing degree and salary values.

    Args:
        df (DataFrame): Input DataFrame containing degree and salary data.

    Returns:
        dict:
            {
                "correlation": float or None,
                "salary_by_degree": DataFrame
            }

            - correlation: Pearson correlation coefficient rounded to 4 decimals.
            - salary_by_degree: Aggregated salary statistics per degree level.
    """
    filtered = df.filter(
        (col("degree_level").isNotNull()) &
        (col("degree_level") > 0) &
        (col("annualized_salary_avg").isNotNull()) &
        (col("annualized_salary_avg") > 0)
    )

    correlation = filtered.stat.corr("degree_level", "annualized_salary_avg")

    salary_by_degree = (
        filtered.groupBy("degree_name", "degree_level")
        .agg(
            count("*").alias("posting_count"),
            spark_round(avg("annualized_salary_avg"), 2).alias("avg_salary"),
            spark_round(
                expr("percentile_approx(annualized_salary_avg, 0.5, 10000)"),
                2
            ).alias("median_salary"),
        )
        .orderBy("degree_level")
    )

    return {
        "correlation": round(correlation, 4) if correlation is not None else None,
        "salary_by_degree": salary_by_degree
    }


# ==========================================================
# KPI 4 – Highest Salary per Agency
# ==========================================================
def kpi4_highest_salary_per_agency(df: DataFrame, top_n: int = 10) -> DataFrame:
    """
    Identify the highest-paying job per agency.

    Uses a window function to rank job postings within each agency
    by annualized_salary_to and selects the top-ranked entry.

    Args:
        df (DataFrame): Input DataFrame containing agency and salary data.
        top_n (int, optional): Number of top agencies to return
                               based on highest salary. Defaults to 10.

    Returns:
        DataFrame: DataFrame containing:
            - agency
            - business_title
            - job_category
            - highest_salary
    """
    filtered = df.filter(
        (col("agency").isNotNull()) &
        (col("annualized_salary_to").isNotNull()) &
        (col("annualized_salary_to") > 0)
    )

    window = Window.partitionBy("agency").orderBy(desc("annualized_salary_to"))

    return (
        filtered.withColumn("rank", row_number().over(window))
        .filter(col("rank") == 1)
        .select(
            "agency",
            "business_title",
            "job_category",
            spark_round(col("annualized_salary_to"), 2).alias("highest_salary"),
        )
        .orderBy(desc("highest_salary"))
        .limit(top_n)
    )


# ==========================================================
# KPI 5 – Avg Salary per Agency (Last 2 Years)
# ==========================================================
def kpi5_avg_salary_per_agency_last_2_years(
    df: DataFrame,
    current_date: str = "2019-01-01",
    top_n: int = 15
) -> DataFrame:
    """
    Compute average salary per agency over the last two years.

    Determines a cutoff date based on the provided current_date,
    filters postings within the last 730 days, and calculates:
    - Posting count
    - Average salary per agency

    Args:
        df (DataFrame): Input DataFrame with posting dates and salary data.
        current_date (str, optional): Reference date in 'YYYY-MM-DD' format.
                                      Defaults to "2019-01-01".
        top_n (int, optional): Number of top agencies to return.
                               Defaults to 15.

    Returns:
        DataFrame: Aggregated DataFrame ordered by descending average salary.
    """
    if current_date is None:
        current_date = datetime.today().strftime("%Y-%m-%d")

    cutoff = (
        datetime.strptime(current_date, "%Y-%m-%d") - timedelta(days=730)
    ).strftime("%Y-%m-%d")

    filtered = df.filter(
        (col("agency").isNotNull()) &
        (col("posting_date") >= to_date(lit(cutoff))) &
        (col("annualized_salary_avg").isNotNull()) &
        (col("annualized_salary_avg") > 0)
    )

    return (
        filtered.groupBy("agency")
        .agg(
            count("*").alias("posting_count"),
            spark_round(avg("annualized_salary_avg"), 2).alias("avg_salary"),
        )
        .orderBy(desc("avg_salary"))
        .limit(top_n)
    )


# ==========================================================
# KPI 6 – Highest Paid Skills
# ==========================================================
def kpi6_highest_paid_skills(
    df: DataFrame,
    min_occurrences: int = 5,
    top_n: int = 20
) -> DataFrame:
    """
    Identify the highest-paying skills across job postings.

    Explodes the skills_array column to analyze individual skills,
    computes occurrence count, average salary, and median salary,
    and filters out rarely occurring skills.

    Args:
        df (DataFrame): Input DataFrame with skills_array and salary data.
        min_occurrences (int, optional): Minimum number of occurrences
                                         required for a skill to be included.
                                         Defaults to 5.
        top_n (int, optional): Number of top skills to return.
                               Defaults to 20.

    Returns:
        DataFrame: Aggregated DataFrame containing:
            - skill
            - occurrences
            - avg_salary
            - median_salary
    """
    filtered = df.filter(
        (col("skills_array").isNotNull()) &
        (col("annualized_salary_avg").isNotNull()) &
        (col("annualized_salary_avg") > 0)
    )

    exploded = filtered.select(
        explode(col("skills_array")).alias("skill"),
        col("annualized_salary_avg"),
    )

    return (
        exploded.groupBy("skill")
        .agg(
            count("*").alias("occurrences"),
            spark_round(avg("annualized_salary_avg"), 2).alias("avg_salary"),
            spark_round(
                expr("percentile_approx(annualized_salary_avg, 0.5, 10000)"),
                2
            ).alias("median_salary"),
        )
        .filter(col("occurrences") >= min_occurrences)
        .orderBy(desc("avg_salary"))
        .limit(top_n)
    )


# ==========================================================
# COMPUTE ALL KPIs
# ==========================================================
def compute_all_kpis(df: DataFrame) -> dict:
    """
    Compute all KPI metrics from the job postings dataset.

    Applies schema normalization before calculating KPIs and
    returns all results in a structured dictionary.

    Args:
        df (DataFrame): Raw input DataFrame containing job postings data.

    Returns:
        dict:
            {
                "top_categories": DataFrame,
                "salary_by_category": DataFrame,
                "degree_correlation": dict,
                "highest_salary_per_agency": DataFrame,
                "avg_salary_last_2_years": DataFrame,
                "highest_paid_skills": DataFrame
            }
    """
    # Normalize schema for data write
    df = normalize_schema(df)

    kpis = {
        "top_categories": kpi1_top_job_categories(df),
        "salary_by_category": kpi2_salary_distribution_by_category(df),
        "degree_correlation": kpi3_degree_salary_correlation(df),
        "highest_salary_per_agency": kpi4_highest_salary_per_agency(df),
        "avg_salary_last_2_years": kpi5_avg_salary_per_agency_last_2_years(df),
        "highest_paid_skills": kpi6_highest_paid_skills(df)
    }

    return kpis