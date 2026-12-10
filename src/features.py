"""Feature groups.

Each group is a function that adds columns to the frame and the list of
names it adds. build_features(df, groups) applies the chosen groups in order.
All features here use only the row itself and the other rows of its search,
so they are computed the same way for train, validation and test.
"""
import numpy as np

# Raw columns as given. category is the same for the whole search, so it can
# only change the order together with other features. location_id and day are
# left out: location is a code without order, and test days (8-12) never
# appear in train (0-4).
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


def _by_search(df):
    return df.groupby("search_id", sort=False)


def _rank(df, col):
    """Percentile rank inside the search, 0..1 (ties get the average rank, NaN stays NaN)."""
    return _by_search(df)[col].rank(pct=True)


def add_raw(df):
    return RAW_FEATURES


def add_search_pctr(df):
    """Search size and pctr compared with the other items of the same search."""
    by_search = _by_search(df)
    df["search_size"] = by_search["pctr"].transform("size").astype("float32")
    df["pctr_rank"] = _rank(df, "pctr")
    df["pctr_to_max"] = df["pctr"] / by_search["pctr"].transform("max")
    df["pctr_minus_median"] = df["pctr"] - by_search["pctr"].transform("median")
    return ["search_size", "pctr_rank", "pctr_to_max", "pctr_minus_median"]


def add_search_item(df):
    """Price and age compared with the search: "the cheapest", "the newest"."""
    names = []
    for col, short in [("price", "price"), ("item_age_days", "age")]:
        # log scale: a 2x difference in price means the same at 500 and at 50 000
        log_value = np.log1p(df[col].clip(lower=0))
        df[f"{short}_rank"] = _rank(df, col)
        df[f"log_{short}_minus_median"] = log_value - log_value.groupby(df["search_id"]).transform("median")
        names += [f"{short}_rank", f"log_{short}_minus_median"]
    return names


def add_search_user(df):
    """User-history features compared inside the search.

    In test the history is frozen, and "hours since view" grows by the same
    24 * k for every item of a search. Ranks and differences inside the
    search do not change under such a shift.
    """
    hours = "user_logcat_hours_since_view"
    df["logcat_hours_rank"] = _rank(df, hours)
    df["logcat_hours_minus_min"] = df[hours] - _by_search(df)[hours].transform("min")
    df["logcat_share_rank"] = _rank(df, "user_logcat_view_share_7d")
    df["price_vs_user_median_rank"] = _rank(df, "price_vs_user_logcat_median_7d")
    return ["logcat_hours_rank", "logcat_hours_minus_min", "logcat_share_rank", "price_vs_user_median_rank"]


def add_text(df):
    """Query-title match features, read from the cache (see src/text_features.py)."""
    from src.text_features import TEXT_FEATURES, load_text_features

    part = "test" if df["day"].min() >= 8 else "train"
    text = load_text_features(part)
    merged = df[["search_id", "item_id"]].merge(text, on=["search_id", "item_id"], how="left", validate="one_to_one")
    for col in TEXT_FEATURES:
        df[col] = merged[col].to_numpy()
    return list(TEXT_FEATURES)


TEXT_GROUPS = set()  # groups that need the query/title columns in the frame (text features use their own cache)

GROUPS = {
    "text": add_text,
    "raw": add_raw,
    "search_pctr": add_search_pctr,
    "search_item": add_search_item,
    "search_user": add_search_user,
}


def build_features(df, groups=("raw",)):
    """Add the columns of the chosen groups. Returns (df, feature names)."""
    df = df.copy()
    names = []
    for group in groups:
        names += GROUPS[group](df)
    return df, names
