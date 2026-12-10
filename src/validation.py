"""Time-based validation split and simulation of the frozen user history.

In test the user history is frozen at the start of the test period (day 8):
on test day d the "hours since last view" are larger by about 24 * (d - 8),
and the 7-day view counters do not include views made during the test period.
"""

HOURS_SINCE_COLUMNS = ["user_item_hours_since_view", "user_logcat_hours_since_view"]
MAX_HOURS_IN_WINDOW = 192.0  # max observed in both train and test: 7-day window + the day itself

# name -> (train days, validation days)
SPLITS = {
    "main": ([0, 1, 2], [3, 4]),     # main scheme: 3 days to train, 2 to validate
    "gap": ([0, 1], [4]),            # 2-day gap between train and validation, like the 3-day gap before test
    "two_days": ([1, 2], [3, 4]),    # less training data: how does the best iteration scale with data size?
}


def split(df, name="main"):
    """Return (train_part, val_part) for a named split."""
    train_days, val_days = SPLITS[name]
    train_part = df[df.day.isin(train_days)].reset_index(drop=True)
    val_part = df[df.day.isin(val_days)].reset_index(drop=True)
    return train_part, val_part


def freeze_history(df, first_day=None, extra_days=0):
    """Imitate test-time frozen history on validation days.

    For day d we add 24 * (d - first_day + extra_days) hours to the
    "hours since view" features, as if the history had stopped updating at
    first_day. The history window is 7 full days before the day of the
    impression, so "hours since view" never exceeds ~192 (7 * 24 + 24) in
    train or test. A shifted value above that means the view has left the
    window: in test such values are missing, so we set them to NaN too.

    extra_days shifts all days further; it is used for a stress test
    ("what if the history were frozen k days earlier").

    This is only a partial imitation:
    - if the user viewed the item (or category) between first_day and d, the
      real frozen value would be even larger, but we have no user id and no
      view timestamps to recompute that;
    - the 7-day counters (user_views_7d etc.) are left as they are, although
      in test they shrink as days leave the window.
    """
    df = df.copy()
    first_day = df.day.min() if first_day is None else first_day
    shift = (24.0 * (df.day - first_day + extra_days)).astype("float32")
    for col in HOURS_SINCE_COLUMNS:
        shifted = df[col] + shift  # NaN (never viewed) stays NaN
        df[col] = shifted.where(shifted <= MAX_HOURS_IN_WINDOW)
    return df


def drop_searches_without_actions(df):
    """Searches where every target is 0 give no gradient in lambdarank and are skipped by the metric."""
    has_action = df.groupby("search_id", sort=False).target.transform("max") > 0
    return df[has_action].reset_index(drop=True)


def group_sizes(df):
    """Group sizes in row order; df must be sorted by search_id."""
    assert df.search_id.is_monotonic_increasing, "rows must be sorted by search_id"
    return df.groupby("search_id", sort=False).size().to_numpy()


def per_day_ndcg(per_search, val_part):
    """Mean NDCG@10 by day, from per-search values."""
    day_of_search = val_part.drop_duplicates("search_id").set_index("search_id").day
    return per_search.groupby(day_of_search.reindex(per_search.index)).mean()
