"""Project paths and constants. All paths are relative to the repository root.

The data folder can be overridden with the DATA_DIR environment variable,
so the code runs on any machine without editing paths.
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_DIR / "data"))

TRAIN_PATH = DATA_DIR / "train.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"
PACK_SCRIPT_PATH = DATA_DIR / "pack_submission.py"

CACHE_DIR = REPO_DIR / "cache"            # parquet copies of the data and feature caches
EXPERIMENTS_DIR = REPO_DIR / "experiments"
RESULTS_PATH = EXPERIMENTS_DIR / "results.csv"
SUBMISSIONS_DIR = REPO_DIR / "submissions"

SEED = 42
NDCG_K = 10
