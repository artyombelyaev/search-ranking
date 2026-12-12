"""Build the submission from scratch: train on all train days, score test, pack.

Run:
  python -m src.make_submission --attempt 2       # writes submissions/attempt_02-top10.txt
  python -m src.make_submission --check           # same pipeline on days 0-2 -> 3-4, prints val NDCG@10
  add --model lgb for LightGBM lambdarank (attempt 01). The default is CatBoost YetiRank (attempt 02):
  equal to LightGBM on validation within noise, better on the leaderboard.

The full CSV goes to submissions/submission_NN.csv (not committed, too large);
the packed top-10 file is small and is committed.
"""
import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src import config, data
from src.evaluate import log_scores
from src.features import build_features
from src.model import train_catboost, train_ranker
from src.validation import freeze_history, split

FINAL_GROUPS = ("raw", "search_item", "text")
# Training on days 0-2 the validation NDCG is flat from ~700 to ~1150 iterations
# with the peak near 900 (runs it_curve_*). The best iteration grew in proportion
# to the training data (days 1-2: ~414, days 0-2: ~690), so for 5 days we take
# 900 * 5 / 3 = 1500.
# CatBoost (lr 0.05) by the same protocol: best iterations on days 0-2 were
# 247/200/310 (mean ~250), so 250 * 5 / 3 ~ 420 for 5 days.
ITERATIONS = {"lgb": {"val": 900, "final": 1500}, "catboost": {"val": 250, "final": 420}}


def fit_predict(train_df, score_df, iterations, model_type="catboost"):
    train_part, features = build_features(train_df, FINAL_GROUPS)
    score_part, _ = build_features(score_df, FINAL_GROUPS)
    missing = score_part[features].isna().all()
    assert not missing.any(), f"features missing entirely: {list(missing[missing].index)}"
    if model_type == "lgb":
        model = train_ranker(train_part, features, num_boost_round=iterations)
    else:
        model = train_catboost(train_part, features, cat_features=("category",), iterations=iterations,
                               params={"verbose": 0})
    return score_part, model.predict(score_part[features])


def check(model_type="catboost"):
    """The submission pipeline on the validation split: must match the validation runs."""
    train_part, val_part = split(data.load("train"), "main")
    val_part = freeze_history(val_part, first_day=3)
    iterations = ITERATIONS[model_type]["val"]
    scored, scores = fit_predict(train_part, val_part, iterations, model_type)
    suffix = "" if model_type == "lgb" else f"_{model_type}"
    log_scores(f"submission_pipeline_check{suffix}",
               f"make_submission pipeline ({model_type}) on days 0-2 -> 3-4, {iterations} iterations",
               scored, scores, "main", True, base_name="p_l7" if model_type == "lgb" else "cb")


def validate_submission(submission):
    """The same checks as pack_submission.py, done before packing."""
    sample = pd.read_csv(config.SAMPLE_SUBMISSION_PATH, usecols=["search_id", "item_id"], dtype="string")
    assert not submission.duplicated(["search_id", "item_id"]).any(), "duplicate pairs"
    assert np.isfinite(submission["score"]).all(), "non-finite scores"
    assert len(submission) == len(sample), f"{len(submission)} rows, expected {len(sample)}"
    merged = sample.merge(submission, on=["search_id", "item_id"], how="left")
    assert merged["score"].notna().all(), "some pairs of sample_submission have no score"


def make(attempt, model_type="catboost"):
    packed = config.SUBMISSIONS_DIR / f"attempt_{attempt:02d}-top10.txt"
    full = config.SUBMISSIONS_DIR / f"submission_{attempt:02d}.csv"
    if packed.exists():
        sys.exit(f"{packed} already exists; the packing script refuses to overwrite it")

    start = time.time()
    test, scores = fit_predict(data.load("train"), data.load("test"), ITERATIONS[model_type]["final"], model_type)
    submission = pd.DataFrame({"search_id": test["search_id"], "item_id": test["item_id"], "score": scores})
    validate_submission(submission)
    print("score by test day:\n", submission.assign(day=test["day"]).groupby("day")["score"].describe().round(3))
    print(f"Spearman correlation with pctr: {submission['score'].corr(test['pctr'], method='spearman'):.3f}")

    submission.to_csv(full, index=False)
    subprocess.run([sys.executable, str(config.PACK_SCRIPT_PATH), str(full), "--candidates", str(config.TEST_PATH),
                    "--output", str(packed)], check=True)
    print(f"done in {time.time() - start:.0f} s: {packed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--model", default="catboost", choices=["lgb", "catboost"])
    args = parser.parse_args()
    if args.check:
        check(args.model)
    elif args.attempt:
        make(args.attempt, args.model)
    else:
        parser.error("use --attempt N or --check")
