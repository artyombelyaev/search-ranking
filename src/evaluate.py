"""Scoring predictions on validation and running one LightGBM experiment end to end."""
import time

import pandas as pd

from src import config, data
from src.experiment_log import log_run
from src.features import build_features
from src.metrics import bootstrap_ci, ndcg_per_search, paired_bootstrap_diff
from src.model import CATBOOST_PARAMS, DEFAULT_PARAMS, best_iteration, predict, train_catboost, train_ranker
from src.validation import SPLITS, freeze_history, per_day_ndcg, split

RUNS_DIR = config.CACHE_DIR / "runs"  # per-search NDCG of every run, for paired comparisons


def load_per_search(name):
    return pd.read_parquet(RUNS_DIR / f"{name}.parquet")["ndcg"]


def load_scores(name):
    return pd.read_parquet(RUNS_DIR / f"{name}_scores.parquet")


def log_scores(name, description, val_df, scores, split_name, frozen, base_name=None,
               n_features=None, params=None, best_iteration=None, train_seconds=None, save_scores=False):
    """Compute NDCG@10 with a bootstrap CI, save per-search values and append to results.csv.

    If base_name is given, also report the paired bootstrap CI of the difference
    with that earlier run (same validation searches).
    """
    per_search = ndcg_per_search(val_df.search_id, val_df.item_id, val_df.target, scores)
    low, high, _ = bootstrap_ci(per_search)
    by_day = {int(day): round(float(v), 4) for day, v in per_day_ndcg(per_search, val_df).items()}

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    per_search.to_frame().to_parquet(RUNS_DIR / f"{name}.parquet")
    if save_scores:  # row-level validation scores, needed to blend models later
        pd.DataFrame({"search_id": val_df["search_id"].to_numpy(), "item_id": val_df["item_id"].to_numpy(),
                      "target": val_df["target"].to_numpy(), "day": val_df["day"].to_numpy(),
                      "score": scores}).to_parquet(RUNS_DIR / f"{name}_scores.parquet", index=False)

    diff = {}
    if base_name is not None:
        base = load_per_search(base_name)
        diff_low, diff_high, _ = paired_bootstrap_diff(per_search, base)
        common = per_search.index.intersection(base.index)
        diff = {"base_name": base_name,
                "diff_vs_base": float(per_search[common].mean() - base[common].mean()),
                "diff_ci_low": diff_low, "diff_ci_high": diff_high}

    row = log_run(name=name, description=description, split=split_name, frozen_history=frozen,
                  n_features=n_features, params=params, best_iteration=best_iteration,
                  val_ndcg=float(per_search.mean()), ci_low=low, ci_high=high,
                  ndcg_by_day=by_day, train_seconds=train_seconds, **diff)
    message = f"[{name}] NDCG@10 {row['val_ndcg']:.4f} [{low:.4f}, {high:.4f}] by day {by_day}"
    if diff:
        message += (f" | vs {base_name}: {diff['diff_vs_base']:+.4f} "
                    f"[{diff['diff_ci_low']:+.4f}, {diff['diff_ci_high']:+.4f}]")
    print(message)
    return per_search


def prepare_split(split_name="main", frozen=True, groups=("raw",), text=False, extra_days=0):
    """Load train, split by days, freeze history on validation, build features.

    Features are built after freezing, so validation features see the same
    shifted values as test features would.
    """
    df = data.load("train", text=text)
    train_part, val_part = split(df, split_name)
    del df
    if frozen:
        val_part = freeze_history(val_part, first_day=min(SPLITS[split_name][1]), extra_days=extra_days)
    train_part, features = build_features(train_part, groups)
    val_part, _ = build_features(val_part, groups)
    return train_part, val_part, features


def run_model(name, description, train_part, val_part, features, split_name="main", frozen=True,
              params=None, base_name=None, model_type="lgb", cat_features=(), save_scores=False):
    """Train a ranker (LightGBM lambdarank or CatBoost YetiRank) with early stopping on validation, log it."""
    start = time.time()
    if model_type == "lgb":
        model = train_ranker(train_part, features, valid_df=val_part, params=params)
        defaults = DEFAULT_PARAMS
    else:
        model = train_catboost(train_part, features, cat_features, valid_df=val_part, params=params)
        defaults = CATBOOST_PARAMS
    seconds = round(time.time() - start, 1)
    scores = predict(model, val_part, features)
    changed = {k: v for k, v in {**defaults, **(params or {})}.items() if defaults.get(k) != v}
    logged_params = {"model": model_type, **changed} if model_type != "lgb" else (changed or "default")
    if cat_features:
        logged_params = {**logged_params, "cat_features": sorted(set(cat_features) & set(features))}
    log_scores(name, description, val_part, scores, split_name, frozen, base_name=base_name,
               n_features=len(features), params=logged_params, best_iteration=best_iteration(model),
               train_seconds=seconds, save_scores=save_scores)
    return model, scores
