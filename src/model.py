"""LightGBM lambdarank: training and prediction."""
import lightgbm as lgb

from src.config import NDCG_K, SEED
from src.validation import drop_searches_without_actions, group_sizes

DEFAULT_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [NDCG_K],
    # Linear gain as in the competition metric. LightGBM's default is 2^label - 1,
    # which would weight a contact (3) as 7 instead of 3.
    "label_gain": [0, 1, 2, 3],
    # Small, strongly regularized trees: clicks are rare and noisy, so large
    # trees mostly fit noise. Stage 1 (raw features): 63 leaves 0.2689, 15 leaves
    # 0.2764. Stage 2 (raw + search_item + text, 3 seeds): 7 leaves beat 15 by
    # +0.0015 [+0.0003, +0.0027], 31 leaves were -0.0009. Runs logged before this
    # change with params "default" used 15 leaves, min_data_in_leaf 1000, lr 0.05.
    "learning_rate": 0.02,
    "num_leaves": 7,
    "min_data_in_leaf": 2000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def _dataset(df, features, reference=None):
    return lgb.Dataset(df[features], label=df["target"], group=group_sizes(df),
                       reference=reference, free_raw_data=True)


def train_ranker(train_df, features, valid_df=None, params=None, num_boost_round=2000,
                 early_stopping_rounds=100):
    """Train on searches with at least one action.

    If valid_df is given, it is used for early stopping. Searches without actions
    are removed from it too: LightGBM counts such searches as NDCG = 1, our metric
    skips them, and removing them makes LightGBM's number match ours.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    train_set = _dataset(drop_searches_without_actions(train_df), features)
    callbacks = [lgb.log_evaluation(200)]
    valid_sets = []
    if valid_df is not None:
        valid_sets = [_dataset(drop_searches_without_actions(valid_df), features, reference=train_set)]
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
    return lgb.train(params, train_set, num_boost_round=num_boost_round,
                     valid_sets=valid_sets, callbacks=callbacks)
