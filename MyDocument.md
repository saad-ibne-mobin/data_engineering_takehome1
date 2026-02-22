# NYC Jobs Analysis - Documentation

## Project Overview
This project analyzes NYC job postings data using PySpark to extract insights about job categories, salary distributions, skills, and agency-level metrics.

## Key Assumptions

### Salary Normalization
- **Annual**: Used as-is
- **Hourly**: Converted assuming 2,080 hours/year (40 hours/week × 52 weeks)
- **Daily**: Converted assuming 260 working days/year
- Null or empty salary frequencies are excluded from calculations

### Date Field Selection
- **Primary date field**: `Posting Date` is used for time-based analysis (e.g., "last 2 years")
- **Last 2 years**: Calculated from current date (Jan 01, 2019) backwards to Jan 01, 2019

### Deduplication Strategy
- **Unique key**: Combination of (Job ID, Posting Type, Posting Date)
- When duplicates exist, we keep the record with the latest `Posting Updated` timestamp
- Rationale: Same job may be reposted internally/externally

### Degree Level Extraction
- Extracted from "Minimum Qual Requirements" field using regex patterns
- Mapped to ordinal scale: High School (1), Associate (2), Bachelor (3), Master (4), Doctorate (5)
- Multiple degrees → highest degree is used
- No degree mentioned → classified as "Not Specified"

### Skills Analysis
- Skills extracted from "Preferred Skills" column
- Text preprocessing: lowercased, punctuation removed, stop words filtered
- Only skills appearing in ≥5 postings are included to reduce noise
- Salary correlation computed only for full-time positions with valid annual salaries

## Data Quality Observations

### Issues Identified
1. **Type mismatches**: Numeric fields (Salary Range From/To, # Of Positions) stored as strings
2. **Multiline fields**: Job descriptions contain newlines and quotes within CSV fields
3. **Duplicate Job IDs**: Same Job ID appears multiple times with different posting types/dates
4. **Missing values**: Many salary fields are null or empty strings
5. **Inconsistent formatting**: Free-text fields have varying formats and quality

### Data Cleaning Applied
- Cast numeric fields to appropriate types (double, int)
- Parse date fields to proper date type
- Normalize string fields (trim whitespace, empty → null)
- Handle multiline CSV parsing with proper quote/escape handling
- Remove records with critical missing values for specific KPIs

## Feature Engineering Techniques Applied

### 1. Annualized Salary Calculation
- **Purpose**: Standardize salaries across different frequency types for comparison
- **Implementation**: Conversion factors applied based on salary frequency
- **Impact**: Enables cross-category salary comparisons and correlation analysis

### 2. Temporal Features
- **Posting Year**: Extracted from Posting Date
- **Posting Month**: Extracted from Posting Date  
- **Days to Post Until**: Calculated difference between Posting Date and Post Until
- **Purpose**: Enable trend analysis and time-based filtering

### 3. Degree Level Ordinal
- **Purpose**: Quantify educational requirements for correlation analysis
- **Implementation**: Regex-based extraction + ordinal mapping
- **Impact**: Enables statistical correlation between education and salary

### 4. Skill Tokenization
- **Purpose**: Enable skill-level salary analysis
- **Implementation**: Text splitting, cleaning, explosion into individual skills
- **Impact**: Identifies highest-paying skills in the market

## Challenges Encountered

### 1. Text Extraction Complexity
Free-text fields (job descriptions, requirements, skills) are unstructured and require heuristic approaches. Degree extraction and skill tokenization may have false positives/negatives.

### 2. Salary Frequency Normalization
Converting between hourly/daily/annual requires assumptions that may not reflect actual working patterns (overtime, part-time schedules, seasonal work).

### 3. Data Completeness
Significant portion of records have missing salary information, limiting the scope of salary-based analysis.

### 4. Categorical Consistency
Job categories and agency names have some inconsistencies (capitalization, abbreviations) requiring normalization.

## KPI Implementation Notes

### 1. Top 10 Job Postings per Category
- Grouped by Job Category, counted, ordered descending
- Visualization: Horizontal bar chart

### 2. Salary Distribution per Job Category
- Computed percentiles (25th, 50th, 75th) of annualized salary
- Filtered to full-time positions only
- Visualization: Box plot

### 3. Degree vs Salary Correlation
- Computed Pearson correlation between degree level ordinal and annualized salary
- Also calculated average salary per degree level for interpretation
- Visualization: Scatter plot with trend line

### 4. Highest Salary Job per Agency
- Used window function partitioned by Agency, ordered by salary descending
- Took top record per agency
- Visualization: Table with top 10 agencies

### 5. Average Salary per Agency (Last 2 Years)
- Filtered postings from Jan 2019 onwards
- Grouped by Agency, computed mean of annualized salary
- Visualization: Horizontal bar chart (top 15)

### 6. Highest Paid Skills
- Exploded skills, grouped by skill, computed average salary
- Filtered to skills appearing in ≥5 postings
- Visualization: Horizontal bar chart (top 20)

## Deployment Considerations

### How to Run the Pipeline

#### Local Execution
```bash
spark-submit src/pipeline.py --input nyc-jobs.csv --output processed/
```

#### Production Deployment Options

**Option 1: Scheduled Batch (Recommended)**
- **Tools**: Apache Airflow / Azure Data Factory / AWS Glue
- **Schedule**: Daily/Weekly depending on data update frequency
- **Benefits**: Reliable, auditable, easy to monitor

**Option 2: Event-Driven**
- **Trigger**: New file arrival in cloud storage (S3/ADLS)
- **Tools**: AWS Lambda + Glue / Azure Function + Databricks
- **Benefits**: Near real-time processing

**Option 3: Container-Based**
- **Tools**: Docker + Kubernetes with Spark operator
- **Benefits**: Portable, scalable, cloud-agnostic

### Proposed Architecture
```
[Data Source] → [Ingestion] → [Cleaning] → [Feature Engineering] → [KPI Computation] → [Storage]
                                                                                          ↓
                                                                                    [Visualization/BI Tools]
```

### Storage Strategy
- **Raw data**: CSV in cloud storage (S3/ADLS)
- **Processed data**: Parquet format, partitioned by posting_year
- **KPI outputs**: Parquet/Delta tables for BI tool consumption
- **Metadata**: Job execution logs, data quality metrics

### Monitoring & Alerting
- Track row counts at each stage (detect data loss)
- Monitor null percentages for critical fields
- Alert on pipeline failures or data quality threshold breaches
- Log execution time for performance tracking

## Testing Strategy

### Unit Tests
- Test each transformation function in isolation
- Use small mock DataFrames with known inputs/outputs
- Test edge cases (nulls, zeros, invalid formats)

### Integration Tests
- Test end-to-end pipeline on sample dataset
- Validate output schema and data types
- Check KPI outputs against expected ranges

### Data Quality Tests
- Validate no duplicate Job IDs after deduplication
- Ensure annualized salaries are within reasonable ranges
- Check that date fields are properly parsed

## Performance Considerations

### Optimization Techniques Applied
- **Caching**: Cache cleaned DataFrame before multiple KPI computations
- **Partitioning**: Output data partitioned by year for efficient querying
- **Column pruning**: Select only required columns for each KPI
- **Broadcast joins**: Use for small lookup tables (if added later)

### Scalability
- Current implementation tested on small dataset (~1 file)
- For larger datasets (millions of records):
  - Consider repartitioning after cleaning
  - Use coalesce when writing output to control file count
  - Consider Delta Lake for incremental processing

## Learnings

### What Worked Well
1. Modular function design made testing straightforward
2. PySpark's window functions simplified agency-level analysis
3. Feature engineering significantly improved analysis quality

### What Could Be Improved
1. More sophisticated NLP for skill extraction (e.g., using spaCy)
2. Machine learning model to predict salary based on job description
3. Time-series analysis of salary trends over years
4. Geographic analysis if location data were standardized

### Best Practices Applied
- Separation of concerns (ingest → clean → feature → KPI)
- Type safety with explicit schemas where possible
- Comprehensive error handling and logging
- Documentation of assumptions and limitations

## Future Enhancements
1. **Interactive Dashboard**: Build Streamlit/Dash app for interactive exploration
2. **Anomaly Detection**: Identify unusual salary postings or patterns
3. **Job Recommendation System**: Match candidates to jobs based on skills
4. **Trend Analysis**: Track how salary/demand changes over time by category
5. **External Data**: Enrich with BLS data, cost of living indices

