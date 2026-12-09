"""Feature sets.

RAW_FEATURES are the columns as given. category is the same for the whole
search, so it can only change the order together with other features.
location_id and day are left out: location is a code without order,
and day is different in test (8-12) from anything seen in train (0-4).
"""
RAW_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def build_features(df):
    """Return (df with feature columns, feature names). Stage 1: raw columns only."""
    return df, list(RAW_FEATURES)
