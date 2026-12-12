"""Stage 1: check the validation scheme with a baseline model on raw features.

Run: python -m src.check_validation [step ...]
Steps:
  params   - a few tree sizes for the raw-feature model (picks the default)
  baseline - pctr and the raw-feature model on the main split (days 0-2 -> 3-4),
             evaluated with and without the frozen-history imitation
  seeds    - the same model with different seeds: how much the score moves by chance
  gap      - train on one day (0, 1, 2 or 3), validate on day 4: does quality
             drop as the gap between train and validation grows?
  stress   - the baseline model on validation with history frozen k extra days
             earlier (k = 0..4): how sensitive is it to the test-time drift?
  imitation - frozen-history imitation on train vs the real test, day by day
All runs are appended to experiments/results.csv.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config, data
from src.evaluate import log_scores, prepare_split, run_model
from src.features import build_features
from src.metrics import bootstrap_ci, ndcg_per_search
from src.model import train_ranker
from src.validation import HOURS_SINCE_COLUMNS, freeze_history

FIG_DIR = config.EXPERIMENTS_DIR / "figures"


def params():
    """A few tree sizes. The first one was the starting default, it stopped after 28 iterations."""
    train_part, val_part, features = prepare_split("main", frozen=True)
    grid = {
        "leaves63": {"num_leaves": 63, "min_data_in_leaf": 100, "lambda_l2": 1.0},
        "leaves63_lr002": {"num_leaves": 63, "min_data_in_leaf": 100, "lambda_l2": 1.0, "learning_rate": 0.02},
        "leaves31_lr002": {"num_leaves": 31, "min_data_in_leaf": 500, "lambda_l2": 1.0, "learning_rate": 0.02},
        "leaves15": {},  # current default
        "leaves7_lr002": {"num_leaves": 7, "min_data_in_leaf": 2000, "learning_rate": 0.02},
    }
    for name, values in grid.items():
        run_model(f"raw_main_{name}", f"raw features, tree size check: {name}", train_part, val_part,
                features, params=values)


def baseline():
    train_part, val_part, features = prepare_split("main", frozen=True)
    log_scores("pctr_main", "pctr as the score", val_part, val_part.pctr.to_numpy(), "main", True)
    model, _ = run_model("raw_main_frozen", "LightGBM lambdarank on raw features",
                         train_part, val_part, features, base_name="pctr_main")

    # The same model on validation without the imitation: how much does it matter?
    _, val_plain, _ = prepare_split("main", frozen=False)
    log_scores("raw_main_plain", "same model as raw_main_frozen, validation without frozen history",
               val_plain, model.predict(val_plain[features], num_iteration=model.best_iteration),
               "main", False, base_name="raw_main_frozen")


def seeds():
    train_part, val_part, features = prepare_split("main", frozen=True)
    for seed in [1, 2, 3]:
        run_model(f"raw_main_frozen_seed{seed}", f"raw features, seed {seed}", train_part, val_part,
                features, params={"seed": seed}, base_name="raw_main_frozen")


def gap():
    df = data.load("train")
    val_part, features = build_features(df[df.day == 4].reset_index(drop=True))
    log_scores("pctr_day4", "pctr as the score, day 4", val_part, val_part.pctr.to_numpy(), "day4", False)
    rows = []
    for train_day in [3, 2, 1, 0]:
        train_part, _ = build_features(df[df.day == train_day].reset_index(drop=True))
        name = f"raw_day{train_day}_to_day4"
        _, scores = run_model(name, f"train on day {train_day} only, validate on day 4 (gap {3 - train_day} days)",
                            train_part, val_part, features, split_name=f"day{train_day}->4", frozen=False)
        per_search = ndcg_per_search(val_part.search_id, val_part.item_id, val_part.target, scores)
        low, high, _ = bootstrap_ci(per_search)
        rows.append({"gap_days": 3 - train_day, "ndcg": per_search.mean(), "low": low, "high": high})
    table = pd.DataFrame(rows).sort_values("gap_days")
    print(table.round(4).to_string(index=False))
    _plot(table.gap_days, table, "days between the training day and day 4",
          "Train on one day, validate on day 4", "gap_one_day_train.png")


def stress():
    train_part, val_part, features = prepare_split("main", frozen=False)
    frozen_val = freeze_history(val_part, first_day=3)
    model = train_ranker(train_part, features, valid_df=frozen_val)
    rows = []
    for extra in range(5):
        shifted = freeze_history(val_part, first_day=3, extra_days=extra)
        scores = model.predict(shifted[features], num_iteration=model.best_iteration)
        per_search = log_scores(f"raw_main_stress{extra}",
                                f"raw model, history frozen {extra} extra days earlier",
                                shifted, scores, "main", True, base_name="raw_main_frozen")
        low, high, _ = bootstrap_ci(per_search)
        rows.append({"extra_days": extra, "ndcg": per_search.mean(), "low": low, "high": high})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    _plot(table.extra_days, table, "extra days of frozen history (hours since view + 24*k)",
          "Raw model under stronger history freezing", "stress_frozen_history.png")


def imitation():
    """Does the frozen-history imitation reproduce the real test distribution?

    Test day d has its history frozen k = d - 8 days ago. We shift all train
    rows (unfrozen history) by 24 * k hours with the same window cut as on
    validation and compare quantiles and the share of missing values with
    the real test day d.
    """
    col = "user_logcat_hours_since_view"
    train = data.load("train", columns=["day", *HOURS_SINCE_COLUMNS])
    test = data.load("test", columns=["day", col])
    rows = []
    for k in range(5):
        imitated = freeze_history(train.assign(day=0), first_day=0, extra_days=k)[col]
        real = test.loc[test.day == 8 + k, col]
        for name, values in [("imitation", imitated), ("test", real)]:
            q = values.quantile([0.25, 0.5, 0.75, 0.9])
            rows.append({"test_day": 8 + k, "k": k, "source": name, "nan_share": values.isna().mean(),
                         "p25": q[0.25], "p50": q[0.5], "p75": q[0.75], "p90": q[0.9]})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))


def _plot(x, table, xlabel, title, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(x, table.ndcg, yerr=[table.ndcg - table.low, table.high - table.ndcg], fmt="o-", capsize=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("val NDCG@10 (95% CI)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=100)
    plt.close(fig)


STEPS = {"params": params, "baseline": baseline, "seeds": seeds, "gap": gap, "stress": stress,
         "imitation": imitation}

if __name__ == "__main__":
    for step in sys.argv[1:] or list(STEPS):
        print(f"\n===== {step}")
        STEPS[step]()
