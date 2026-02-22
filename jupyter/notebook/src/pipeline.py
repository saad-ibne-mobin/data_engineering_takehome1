"""
Main pipeline orchestration for NYC Jobs analysis.
Coordinates ingestion, cleaning, feature engineering, and KPI computation.
"""

import argparse
import logging
from pyspark.sql import SparkSession

# Import custom modules
from ingest import read_nyc_jobs_csv
from cleaning import clean_nyc_jobs, get_data_quality_summary
from features import add_all_features, get_feature_summary
from kpis import compute_all_kpis

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_spark_session(app_name: str = "NYC-Jobs-Analysis") -> SparkSession:
    """
    Create and configure Spark session.
    
    Args:
        app_name: Name of the Spark application
    
    Returns:
        SparkSession: Configured Spark session
    """
    logger.info(f"Creating Spark session: {app_name}")
    
    spark = SparkSession.builder \
        .appName(app_name) \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    
    logger.info(f"Spark version: {spark.version}")
    
    return spark


def run_pipeline(spark: SparkSession, 
                 input_path: str, 
                 output_dir: str = "processed",
                 save_intermediate: bool = True) -> dict:
    """
    Execute the complete data pipeline.
    
    Pipeline stages:
    1. Ingestion: Read CSV with robust parsing
    2. Cleaning: Type casting, deduplication, normalization
    3. Feature Engineering: Annualized salary, temporal, degree, skills
    4. KPI Computation: Calculate all 6 KPIs
    5. Persistence: Save processed data and KPI results
    
    Args:
        spark: Active SparkSession
        input_path: Path to input CSV file
        output_dir: Directory for output files
        save_intermediate: Whether to save intermediate results
    
    Returns:
        dict: Dictionary containing all results and metadata
    """
    logger.info("=" * 80)
    logger.info("STARTING NYC JOBS ANALYSIS PIPELINE")
    logger.info("=" * 80)
    
    results = {}
    
    # Stage 1: Ingestion
    logger.info("\n[STAGE 1/5] Data Ingestion")
    logger.info("-" * 80)
    raw_df = read_nyc_jobs_csv(spark, input_path)
    raw_count = raw_df.count()
    logger.info(f"Loaded {raw_count} raw records")
    results['raw_count'] = raw_count
    
    # Stage 2: Cleaning
    logger.info("\n[STAGE 2/5] Data Cleaning")
    logger.info("-" * 80)
    cleaned_df = clean_nyc_jobs(raw_df)
    cleaned_count = cleaned_df.count()
    logger.info(f"Cleaned data: {cleaned_count} records ({raw_count - cleaned_count} removed)")
    
    # Get data quality summary
    quality_summary = get_data_quality_summary(cleaned_df)
    results['quality_summary'] = quality_summary
    logger.info(f"Data quality summary: {quality_summary['total_records']} records")
    
    # Stage 3: Feature Engineering
    logger.info("\n[STAGE 3/5] Feature Engineering")
    logger.info("-" * 80)
    featured_df = add_all_features(cleaned_df)
    
    # Get feature summary
    feature_summary = get_feature_summary(featured_df)
    results['feature_summary'] = feature_summary
    logger.info(f"Features added: annualized_salary, temporal, degree_level, skills")
    
    # Cache the featured DataFrame for multiple KPI computations
    featured_df.cache()
    logger.info("Cached featured DataFrame for KPI computation")
    
    # Stage 4: KPI Computation
    logger.info("\n[STAGE 4/5] KPI Computation")
    logger.info("-" * 80)
    kpis = compute_all_kpis(featured_df, output_dir=f"{output_dir}/kpis")
    results['kpis'] = kpis
    logger.info("All 6 KPIs computed successfully")
    
    # Stage 5: Persistence
    logger.info("\n[STAGE 5/5] Data Persistence")
    logger.info("-" * 80)
    
    if save_intermediate:
        # Save processed data partitioned by year
        processed_output_path = f"{output_dir}/processed_data"
        logger.info(f"Saving processed data to: {processed_output_path}")
        
        featured_df.write \
            .mode("overwrite") \
            .partitionBy("posting_year") \
            .parquet(processed_output_path)
        
        logger.info("Processed data saved successfully")
        results['processed_output_path'] = processed_output_path
    
    # Unpersist cached DataFrame
    featured_df.unpersist()
    
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"Total records processed: {cleaned_count}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 80 + "\n")
    
    return results


def main():
    """
    Main entry point for command-line execution.
    
    Usage:
        spark-submit src/pipeline.py --input nyc-jobs.csv --output processed/
    """
    parser = argparse.ArgumentParser(
        description="NYC Jobs Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default output directory
  spark-submit src/pipeline.py --input nyc-jobs.csv
  
  # Specify custom output directory
  spark-submit src/pipeline.py --input nyc-jobs.csv --output results/
  
  # Skip saving intermediate results
  spark-submit src/pipeline.py --input nyc-jobs.csv --no-save-intermediate
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input CSV file"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="processed",
        help="Output directory for processed data and KPIs (default: processed)"
    )
    
    parser.add_argument(
        "--no-save-intermediate",
        action="store_true",
        help="Skip saving intermediate processed data"
    )
    
    parser.add_argument(
        "--app-name",
        type=str,
        default="NYC-Jobs-Analysis",
        help="Spark application name"
    )
    
    args = parser.parse_args()
    
    # Create Spark session
    spark = create_spark_session(args.app_name)
    
    try:
        # Run pipeline
        results = run_pipeline(
            spark=spark,
            input_path=args.input,
            output_dir=args.output,
            save_intermediate=not args.no_save_intermediate
        )
        
        logger.info("Pipeline execution completed successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
        raise
    
    finally:
        # Stop Spark session
        spark.stop()
        logger.info("Spark session stopped")


if __name__ == "__main__":
    main()
