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


# CatBoost YetiRank: the same idea as lambdarank (learn the order inside a
# search), built on symmetric trees. Early stopping uses CatBoost's NDCG@10 with
# linear gain (type=Base) and log2 position discount, which matches our metric.
CATBOOST_PARAMS = {
    "loss_function": "YetiRank",
    "eval_metric": "NDCG:top=10;type=Base;denominator=LogPosition",
    "learning_rate": 0.05,
    "depth": 6,
    "random_seed": SEED,
    "thread_count": -1,
    "verbose": 200,
    "allow_writing_files": False,  # no catboost_info/ folder with training logs
}


# Raw query and title as CatBoost text features: words become bag-of-words
# indicators. Only BoW works with ranking losses (NaiveBayes and BM25 calcers are
# classification-only). The dictionary is built from training rows without the
# target and is limited, otherwise training is too slow on this machine.
TEXT_COLUMNS = ["query", "title"]
CATBOOST_TEXT_PROCESSING = {
    "tokenizers": [{"tokenizer_id": "Space", "separator_type": "ByDelimiter", "lowercasing": "true"}],
    "dictionaries": [{"dictionary_id": "Word", "max_dictionary_size": "5000", "occurrence_lower_bound": "50",
                      "gram_order": "1"}],
    "feature_processing": {"default": [{"dictionaries_names": ["Word"], "feature_calcers": ["BoW"],
                                        "tokenizers_names": ["Space"]}]},
}


def with_text_filled(df, features):
    """CatBoost text features must be strings: missing query/title become empty."""
    for col in TEXT_COLUMNS:
        if col in features:
            df[col] = df[col].fillna("").astype(str)
    return df


def _pool(df, features, cat_features):
    from catboost import Pool

    text = [f for f in features if f in TEXT_COLUMNS]
    return Pool(with_text_filled(df[features].copy(), features), label=df["target"],
                group_id=df["search_id"].to_numpy(), cat_features=[f for f in features if f in cat_features],
                text_features=text or None)


def train_catboost(train_df, features, cat_features=(), valid_df=None, params=None, iterations=3000,
                   early_stopping_rounds=100):
    """CatBoost counterpart of train_ranker, with the same data handling.

    cat_features are passed to CatBoost as categorical: it encodes them with
    ordered target statistics instead of treating the code as a number.
    """
    from catboost import CatBoost

    params = {**CATBOOST_PARAMS, **(params or {}), "iterations": iterations}
    if any(f in TEXT_COLUMNS for f in features):
        params["text_processing"] = CATBOOST_TEXT_PROCESSING
    model = CatBoost(params)
    eval_set = None
    if valid_df is not None:
        eval_set = _pool(drop_searches_without_actions(valid_df), features, cat_features)
        params["early_stopping_rounds"] = early_stopping_rounds
        model = CatBoost({**params, "use_best_model": True})
    model.fit(_pool(drop_searches_without_actions(train_df), features, cat_features), eval_set=eval_set)
    return model


def predict(model, df, features):
    """Scores of a trained LightGBM or CatBoost ranker (best iteration if early stopping was used)."""
    if isinstance(model, lgb.Booster):
        return model.predict(df[features], num_iteration=model.best_iteration)
    return model.predict(with_text_filled(df[features].copy(), features))


def best_iteration(model):
    if isinstance(model, lgb.Booster):
        return model.best_iteration
    return model.get_best_iteration()
