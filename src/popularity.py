"""Popularity of items and queries inside a day, without the target.

For every row:
- item_shows_day: in how many searches of the day the item was shown;
- item_shows_rank: percentile rank of that number inside the search;
- query_searches_day: how many searches of the day had the same query.

Counts are taken only inside the row's own part of the data (train or test),
never across them, and use no target. Test has the whole days 8-12, so the
same counts are available there.

Volume matters: a test day has ~3.2 times fewer searches than a train day
(5.4-6.3k against 18-20k). Plain per-day counts would be ~3 times smaller in
test, and validation would not show it, because validation days have train
volume. So each train day is split at random into groups of searches of the
size of a test day, and counts are taken inside such a group. A test day is
one group. The cache is in cache/popularity_<part>.parquet.
"""
import numpy as np
import pandas as pd

from src import config, data

POPULARITY_FEATURES = ["item_shows_day", "item_shows_rank", "query_searches_day"]


def _cache_path(part):
    return config.CACHE_DIR / f"popularity_{part}.parquet"


def _test_searches_per_day():
    test = data.load("test", columns=["day"]).drop_duplicates("search_id")
    return len(test) / test["day"].nunique()


def _groups_of_test_size(searches, group_size, seed=config.SEED):
    """Split the searches of each day at random into groups of about group_size searches."""
    rng = np.random.default_rng(seed)
    group = pd.Series(0, index=searches.index, dtype="int64")
    for day, idx in searches.groupby("day").groups.items():
        n_groups = max(1, round(len(idx) / group_size))
        group[idx] = rng.permutation(len(idx)) % n_groups
    return searches["day"].astype("int64") * 100 + group


def build_popularity(part):
    df = data.load(part, columns=["day", "query"])
    searches = df.drop_duplicates("search_id")[["search_id", "day", "query"]].reset_index(drop=True)
    if part == "train":
        searches["block"] = _groups_of_test_size(searches, _test_searches_per_day())
    else:
        searches["block"] = searches["day"].astype("int64")
    searches["query_searches_day"] = searches.groupby(["block", "query"])["search_id"].transform("size")

    df = df.merge(searches[["search_id", "block", "query_searches_day"]], on="search_id", how="left")
    # an item appears at most once per search, so rows per (block, item) = searches with this item
    df["item_shows_day"] = df.groupby(["block", "item_id"])["search_id"].transform("size")
    df["item_shows_rank"] = df.groupby("search_id")["item_shows_day"].rank(pct=True)
    out = df[["search_id", "item_id"] + POPULARITY_FEATURES].copy()
    for col in POPULARITY_FEATURES:
        out[col] = out[col].astype("float32")
    out.to_parquet(_cache_path(part), index=False)
    return out


def load_popularity(part):
    path = _cache_path(part)
    if not path.exists():
        return build_popularity(part)
    return pd.read_parquet(path)


if __name__ == "__main__":
    for part in ("train", "test"):
        pop = build_popularity(part)
        print(part, "\n", pop[POPULARITY_FEATURES].describe(percentiles=[0.5, 0.75, 0.9, 0.99]).round(3))
