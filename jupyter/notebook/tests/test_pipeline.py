"""
Test suite for NYC Jobs Analysis Pipeline.
Tests for data ingestion, cleaning, feature engineering, and KPIs.
"""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features import calculate_annualized_salary, extract_degree_level
from cleaning import normalize_strings, deduplicate_records
from kpis import kpi1_top_job_categories


@pytest.fixture(scope="session")
def spark():
    """
    Create a Spark session for testing.
    """
    spark = SparkSession.builder \
        .master("local[1]") \
        .appName("test") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    yield spark
    
    spark.stop()


class TestCleaning:
    """Tests for cleaning module."""
    
    def test_normalize_strings(self, spark):
        """Test string normalization: trim and empty to null."""
        mock_data = [
            ("1", "  AGENCY A  ", "Category 1"),
            ("2", "", "Category 2"),
            ("3", "AGENCY B", "   "),
        ]
        schema = ["id", "Agency", "Job Category"]
        
        df = spark.createDataFrame(mock_data, schema)
        result = normalize_strings(df, ["Agency", "Job Category"])
        
        rows = result.collect()
        
        assert rows[0]["Agency"] == "AGENCY A"
        assert rows[1]["Agency"] is None
        assert rows[2]["Job Category"] is None
    
    def test_deduplicate_records(self, spark):
        """Test deduplication logic."""
        from pyspark.sql.functions import to_date, lit
        
        mock_data = [
            ("100", "Internal", "2025-01-01", "2025-01-05"),
            ("100", "Internal", "2025-01-01", "2025-01-10"),  # Duplicate, newer update
            ("200", "External", "2025-01-01", "2025-01-02"),
        ]
        schema = ["Job ID", "Posting Type", "Posting Date", "Posting Updated"]
        
        df = spark.createDataFrame(mock_data, schema)
        df = df.withColumn("Posting Date", to_date(lit(df["Posting Date"]))) \
               .withColumn("Posting Updated", to_date(lit(df["Posting Updated"])))
        
        result = deduplicate_records(df)
        
        assert result.count() == 2  # One duplicate removed
        
        # Check that the record with latest Posting Updated is kept
        job_100 = result.filter(result["Job ID"] == "100").collect()[0]
        assert str(job_100["Posting Updated"]) == "2025-01-10"


class TestFeatures:
    """Tests for feature engineering module."""
    
    def test_calculate_annualized_salary_annual(self, spark):
        """Test annualized salary for ANNUAL frequency."""
        mock_data = [
            ("1", "50000", "70000", "ANNUAL"),
        ]
        schema = ["id", "Salary Range From", "Salary Range To", "Salary Frequency"]
        
        df = spark.createDataFrame(mock_data, schema) \
            .withColumn("Salary Range From", df["Salary Range From"].cast("double")) \
            .withColumn("Salary Range To", df["Salary Range To"].cast("double"))
        
        result = calculate_annualized_salary(df)
        row = result.collect()[0]
        
        assert row["annualized_salary_from"] == 50000.0
        assert row["annualized_salary_to"] == 70000.0
        assert row["annualized_salary_avg"] == 60000.0
    
    def test_calculate_annualized_salary_hourly(self, spark):
        """Test annualized salary for HOURLY frequency."""
        mock_data = [
            ("1", "25", "35", "HOURLY"),
        ]
        schema = ["id", "Salary Range From", "Salary Range To", "Salary Frequency"]
        
        df = spark.createDataFrame(mock_data, schema) \
            .withColumn("Salary Range From", df["Salary Range From"].cast("double")) \
            .withColumn("Salary Range To", df["Salary Range To"].cast("double"))
        
        result = calculate_annualized_salary(df)
        row = result.collect()[0]
        
        # 25 * 2080 = 52000, 35 * 2080 = 72800
        assert row["annualized_salary_from"] == 52000.0
        assert row["annualized_salary_to"] == 72800.0
    
    def test_calculate_annualized_salary_daily(self, spark):
        """Test annualized salary for DAILY frequency."""
        mock_data = [
            ("1", "200", "300", "DAILY"),
        ]
        schema = ["id", "Salary Range From", "Salary Range To", "Salary Frequency"]
        
        df = spark.createDataFrame(mock_data, schema) \
            .withColumn("Salary Range From", df["Salary Range From"].cast("double")) \
            .withColumn("Salary Range To", df["Salary Range To"].cast("double"))
        
        result = calculate_annualized_salary(df)
        row = result.collect()[0]
        
        # 200 * 260 = 52000, 300 * 260 = 78000
        assert row["annualized_salary_from"] == 52000.0
        assert row["annualized_salary_to"] == 78000.0
    
    def test_extract_degree_level_bachelor(self, spark):
        """Test degree extraction for Bachelor's degree."""
        mock_data = [
            ("1", "A baccalaureate degree from an accredited college"),
            ("2", "Bachelor's degree in Computer Science required"),
            ("3", "High school diploma or equivalent"),
            ("4", "Master's degree preferred"),
        ]
        schema = ["id", "Minimum Qual Requirements"]
        
        df = spark.createDataFrame(mock_data, schema)
        result = extract_degree_level(df)
        
        rows = result.collect()
        
        assert rows[0]["degree_name"] == "Bachelor"
        assert rows[0]["degree_level"] == 3
        
        assert rows[1]["degree_name"] == "Bachelor"
        assert rows[1]["degree_level"] == 3
        
        assert rows[2]["degree_name"] == "High School"
        assert rows[2]["degree_level"] == 1
        
        assert rows[3]["degree_name"] == "Master"
        assert rows[3]["degree_level"] == 4


class TestKPIs:
    """Tests for KPI calculations."""
    
    def test_kpi1_top_job_categories(self, spark):
        """Test KPI #1: Top job categories by count."""
        mock_data = [
            ("Tech", "Job 1"),
            ("Tech", "Job 2"),
            ("Tech", "Job 3"),
            ("Admin", "Job 4"),
            ("Admin", "Job 5"),
            ("Finance", "Job 6"),
        ]
        schema = ["Job Category", "Business Title"]
        
        df = spark.createDataFrame(mock_data, schema)
        result = kpi1_top_job_categories(df, top_n=3)
        
        rows = result.collect()
        
        assert len(rows) == 3
        assert rows[0]["Job Category"] == "Tech"
        assert rows[0]["posting_count"] == 3
        assert rows[1]["Job Category"] == "Admin"
        assert rows[1]["posting_count"] == 2


class TestSalaryFrequency:
    """Test example from the original notebook."""
    
    def test_get_salary_frequency(self, spark):
        """Test the original get_salary_frequency function."""
        from pyspark.sql import DataFrame
        
        def get_salary_frequency(df: DataFrame) -> list:
            row_list = df.select('Salary Frequency').distinct().collect()
            return [row['Salary Frequency'] for row in row_list]
        
        mock_data = [('A', 'Annual'), ('B', 'Daily'), ('C', 'Annual')]
        expected_result = ['Annual', 'Daily']
        schema = ['id', 'Salary Frequency']
        
        mock_df = spark.createDataFrame(data=mock_data, schema=schema)
        result = get_salary_frequency(mock_df)
        
        # Sort both for comparison (order doesn't matter for distinct)
        assert sorted(result) == sorted(expected_result)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
