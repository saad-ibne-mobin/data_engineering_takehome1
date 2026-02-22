# NYC Jobs Analysis - Test Suite

This directory contains test cases for the NYC Jobs Analysis pipeline.

## Running Tests

### Prerequisites
```bash
pip install pytest pyspark
```

### Run all tests
```bash
# From project root
pytest tests/ -v

# Or from tests directory
cd tests
pytest -v
```

### Run specific test file
```bash
pytest tests/test_pipeline.py -v
```

### Run specific test class
```bash
pytest tests/test_pipeline.py::TestFeatures -v
```

### Run specific test method
```bash
pytest tests/test_pipeline.py::TestFeatures::test_calculate_annualized_salary_hourly -v
```

## Test Coverage

### TestCleaning
- `test_normalize_strings`: Validates trimming and empty-to-null conversion
- `test_deduplicate_records`: Validates deduplication logic with latest update kept

### TestFeatures
- `test_calculate_annualized_salary_annual`: Tests ANNUAL salary passthrough
- `test_calculate_annualized_salary_hourly`: Tests HOURLY to ANNUAL conversion (2080 hrs)
- `test_calculate_annualized_salary_daily`: Tests DAILY to ANNUAL conversion (260 days)
- `test_extract_degree_level_bachelor`: Tests degree extraction and ordinal mapping

### TestKPIs
- `test_kpi1_top_job_categories`: Tests job category counting and ranking

### TestSalaryFrequency
- `test_get_salary_frequency`: Tests the original function from the notebook

## Adding New Tests

Follow the existing pattern:
```python
def test_my_function(self, spark):
    """Test description."""
    # Arrange: Create mock data
    mock_data = [...]
    df = spark.createDataFrame(mock_data, schema)
    
    # Act: Call function
    result = my_function(df)
    
    # Assert: Verify results
    assert result.count() == expected_count
```

## Test Data
All tests use small mock DataFrames created in-memory. No external files required.

## Notes
- Spark session is created once per test session (fixture scope="session")
- Log level set to ERROR to reduce noise during testing
- All tests are isolated and can run independently
