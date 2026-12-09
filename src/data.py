"""Loading train/test with compact dtypes and a parquet cache.

The gzipped CSVs take ~1 GB uncompressed and the machine has 8 GB RAM,
so numbers are stored as float32/int and strings as pyarrow strings.
Text columns (query, title) are loaded only on request.
"""
import pandas as pd

from src import config

ID_COLUMNS = ["search_id", "item_id"]
TEXT_COLUMNS = ["query", "title"]

NUMERIC_DTYPES = {
    "day": "int8",
    "pctr": "float32",
    "price": "float32",
    "item_age_days": "float32",
    "category": "int32",
    "location_id": "int32",
    # 33 train rows have empty user_known/user_history_present, so float, not int
    "user_known": "float32",
    "user_history_present": "float32",
    "user_views_7d": "float32",
    "user_item_views_7d": "float32",
    "user_logcat_views_7d": "float32",
    "user_item_hours_since_view": "float32",
    "user_logcat_view_share_7d": "float32",
    "user_logcat_hours_since_view": "float32",
    "user_logcat_median_view_price_7d": "float32",
    "price_vs_user_logcat_median_7d": "float32",
}
TARGET = "target"


def _csv_path(part):
    return {"train": config.TRAIN_PATH, "test": config.TEST_PATH}[part]


def _cache_path(part):
    return config.CACHE_DIR / f"{part}.parquet"


def _build_cache(part):
    """Read the gzipped CSV once and save it as parquet (all columns)."""
    dtypes = {col: "string[pyarrow]" for col in ID_COLUMNS + TEXT_COLUMNS}
    dtypes.update(NUMERIC_DTYPES)
    if part == "train":
        dtypes[TARGET] = "int8"
    # Empty cells become NaN for numbers and <NA> for text (missing query/title).
    df = pd.read_csv(_csv_path(part), dtype=dtypes, engine="pyarrow")
    config.CACHE_DIR.mkdir(exist_ok=True)
    df.to_parquet(_cache_path(part), index=False, compression="zstd")


def load(part, text=False, columns=None):
    """Load 'train' or 'test'.

    text=False skips query/title, which take most of the memory.
    columns, if given, limits loading to these columns (ids are always kept).
    Rows are sorted by search_id, item_id so groups are contiguous.
    """
    path = _cache_path(part)
    if not path.exists():
        _build_cache(part)
    if columns is None:
        columns = list(NUMERIC_DTYPES) + ([TARGET] if part == "train" else [])
        if text:
            columns += TEXT_COLUMNS
    columns = ID_COLUMNS + [c for c in columns if c not in ID_COLUMNS]
    df = pd.read_parquet(path, columns=columns)
    return df.sort_values(ID_COLUMNS, ignore_index=True)
