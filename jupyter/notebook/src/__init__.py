"""
NYC Jobs Analysis Pipeline Package


Modules:
    - ingest: Robust CSV data ingestion
    - cleaning: Data quality and cleaning operations
    - features: Feature engineering transformations
    - kpis: KPI calculation functions
    - pipeline: Main orchestration logic
"""

# Package-level imports for convenience
from .ingest import read_nyc_jobs_csv
from .cleaning import clean_nyc_jobs, get_data_quality_summary
from .features import add_all_features, get_feature_summary
from .kpis import compute_all_kpis
from .pipeline import run_pipeline, create_spark_session

__all__ = [
    'read_nyc_jobs_csv',
    'clean_nyc_jobs',
    'get_data_quality_summary',
    'add_all_features',
    'get_feature_summary',
    'compute_all_kpis',
    'run_pipeline',
    'create_spark_session'
]
