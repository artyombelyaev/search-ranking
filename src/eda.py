"""Quick EDA: re-check the facts about the data and the simple baselines.

Run: python -m src.eda
Prints the facts and saves figures to experiments/figures/.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data
from src.metrics import ndcg

FIG_DIR = config.EXPERIMENTS_DIR / "figures"
DRIFT_COLUMNS = ["user_logcat_hours_since_view", "user_item_hours_since_view",
                 "user_views_7d", "user_logcat_views_7d", "user_known", "user_history_present"]


def check_metric_against_reference(train):
    """Independent NDCG@10 written the way pack_submission.py ranks rows (pandas sort)."""
    df = train[["search_id", "item_id", "target", "pctr"]].copy()
    ranked = df.sort_values(["search_id", "pctr", "item_id"], ascending=[True, False, True])
    ranked["pos"] = ranked.groupby("search_id", sort=False).cumcount()
    top = ranked[ranked.pos < 10]
    dcg = (top.target / np.log2(top.pos + 2)).groupby(top.search_id).sum()
    ideal = df.sort_values(["search_id", "target"], ascending=[True, False])
    ideal["pos"] = ideal.groupby("search_id", sort=False).cumcount()
    ideal = ideal[ideal.pos < 10]
    idcg = (ideal.target / np.log2(ideal.pos + 2)).groupby(ideal.search_id).sum()
    mask = idcg > 0
    return float((dcg[mask] / idcg[mask]).mean())


def basic_facts(train, test):
    print("== Size")
    for name, df in [("train", train), ("test", test)]:
        sizes = df.groupby("search_id").size()
        print(f"{name}: {len(df):,} rows, {df.search_id.nunique():,} searches, "
              f"days {sorted(df.day.unique())}, search size median {sizes.median():.0f}, "
              f"p10-p90 {sizes.quantile(.1):.0f}-{sizes.quantile(.9):.0f}, max {sizes.max()}")

    print("\n== Overlap")
    # pandas isin uses a hash table; np.isin on millions of strings is very slow
    print("searches in both:", int(test.search_id.drop_duplicates().isin(train.search_id).sum()))
    train_items = train.item_id.drop_duplicates()
    test_items = test.item_id.drop_duplicates()
    print(f"unique test items seen in train: {test_items.isin(train_items).mean():.1%}; "
          f"test rows with such items: {test.item_id.isin(train_items).mean():.1%}")

    print("\n== Target")
    print(train.target.value_counts(normalize=True).sort_index().round(4).to_dict())
    per_search = train.groupby("search_id").target.agg(["max", "sum"])
    print(f"searches with any action: {(per_search['max'] > 0).mean():.1%} "
          f"({(per_search['max'] > 0).sum():,}); with a contact: {(per_search['max'] == 3).sum():,}")
    by_day = train.groupby("day").agg(rows=("target", "size"), open_rate=("target", lambda t: (t > 0).mean()))
    by_day["searches"] = train.groupby("day").search_id.nunique()
    by_day["searches_with_action"] = train[train.target > 0].groupby("day").search_id.nunique()
    print(by_day.round(4).to_string())

    print("\n== Constant within a search? (share of searches with one unique value)")
    for col in ["day", "category", "user_known", "user_views_7d", "user_history_present"]:
        nun = train.groupby("search_id")[col].nunique(dropna=False)
        print(f"  {col}: {(nun == 1).mean():.3f}")

    print("\n== Missing share, train vs test")
    miss = pd.DataFrame({"train": train.isna().mean(), "test": test.isna().mean()})
    print(miss[miss.max(axis=1) > 0].round(3).to_string())

    print("\n== Seen the item before (user_item_views_7d > 0)")
    seen_item = train.user_item_views_7d > 0
    print(f"share of rows: {seen_item.mean():.1%}; action rate seen {(train.target[seen_item] > 0).mean():.2%}"
          f" vs not seen {(train.target[~seen_item] > 0).mean():.2%}")


def drift_by_day(train, test):
    both = pd.concat([train.assign(part="train"), test.assign(part="test")], ignore_index=True)
    table = both.groupby("day").agg(
        logcat_hours_median=("user_logcat_hours_since_view", "median"),
        item_hours_median=("user_item_hours_since_view", "median"),
        views_7d_median=("user_views_7d", "median"),
        user_known=("user_known", "mean"),
        history_present=("user_history_present", "mean"),
    )
    print("\n== User history by day (test history is frozen at day 8)")
    print(table.round(3).to_string())

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["logcat_hours_median", "views_7d_median", "history_present"]):
        ax.plot(table.index, table[col], "o-")
        ax.axvspan(4.5, 7.5, color="grey", alpha=0.2, label="gap (no data)")
        ax.set_title(col)
        ax.set_xlabel("day")
    axes[0].legend()
    fig.suptitle("User history features by day: train 0-4, test 8-12")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "history_drift_by_day.png", dpi=100)
    plt.close(fig)


def text_facts():
    print("\n== Text")
    for part in ["train", "test"]:
        df = data.load(part, columns=["query", "title"])
        print(f"{part}: unique query {df['query'].nunique():,}, unique title {df['title'].nunique():,}, "
              f"missing query {df['query'].isna().mean():.3%}, missing title {df['title'].isna().mean():.3%}, "
              f"title with [скрыто] {df['title'].str.contains('[скрыто]', regex=False).mean():.2%}")
        queries_per_search = df.groupby("search_id")["query"].nunique()
        print(f"  searches with one query: {(queries_per_search <= 1).mean():.3f}")


def baselines(train):
    print("\n== Baselines on the whole train (NDCG@10)")
    rng = np.random.default_rng(config.SEED)
    scores = {
        "item_id order (all scores 0)": np.zeros(len(train)),
        "random": rng.random(len(train)),
        "pctr": train.pctr.to_numpy(),
        "freshness (-item_age_days)": -train.item_age_days.fillna(1e9).to_numpy(),
        "seen item (user_item_views_7d)": train.user_item_views_7d.fillna(0).to_numpy(),
    }
    for name, score in scores.items():
        print(f"  {name}: {ndcg(train.search_id, train.item_id, train.target, score):.4f}")
    print(f"  pctr, reference implementation: {check_metric_against_reference(train):.4f}")


def main():
    train = data.load("train")
    test = data.load("test")
    basic_facts(train, test)
    drift_by_day(train, test)
    baselines(train)
    del train, test
    text_facts()


if __name__ == "__main__":
    main()
