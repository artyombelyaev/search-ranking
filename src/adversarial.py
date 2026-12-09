"""Adversarial validation: can a classifier tell train rows from test rows?

AUC near 0.5 means the two parts look alike; AUC near 1 means some features
shift between train and test. The features the classifier relies on are the
ones that drift. Folds are split by search, so rows of one search never land on
both sides.

Run: python -m src.adversarial
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src import config, data
from src.features import RAW_FEATURES

TRAIN_SAMPLE_ROWS = 1_000_000  # keeps memory low; the AUC does not need all 3.2M rows


def adversarial_auc(train_part, test_part, features, n_folds=3):
    both = pd.concat([train_part.assign(is_test=0), test_part.assign(is_test=1)], ignore_index=True)
    params = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 200,
              "verbose": -1, "seed": config.SEED}
    oof = np.zeros(len(both))
    gain = pd.Series(0.0, index=features)
    for fit_idx, pred_idx in GroupKFold(n_splits=n_folds).split(both, groups=both.search_id):
        model = lgb.train(params, lgb.Dataset(both.loc[fit_idx, features], both.is_test[fit_idx]),
                          num_boost_round=200)
        oof[pred_idx] = model.predict(both.loc[pred_idx, features])
        gain += pd.Series(model.feature_importance("gain"), index=features)
    auc = roc_auc_score(both.is_test, oof)
    share = (gain / gain.sum()).sort_values(ascending=False)
    return auc, share


def single_feature_auc(train_part, test_part, features):
    """|AUC - 0.5| of each feature alone (NaN treated as its own lowest value)."""
    y = np.r_[np.zeros(len(train_part)), np.ones(len(test_part))]
    result = {}
    for col in features:
        values = np.r_[train_part[col].to_numpy(), test_part[col].to_numpy()].astype(float)
        values = np.where(np.isnan(values), -1e12, values)
        result[col] = abs(roc_auc_score(y, values) - 0.5)
    return pd.Series(result).sort_values(ascending=False)


def main():
    columns = RAW_FEATURES + ["day"]
    train = data.load("train", columns=columns)
    train = train.sample(n=TRAIN_SAMPLE_ROWS, random_state=config.SEED)
    test = data.load("test", columns=columns)

    print("== All raw features: train (days 0-4) vs test (days 8-12)")
    auc, share = adversarial_auc(train, test, RAW_FEATURES)
    print(f"AUC {auc:.3f}; gain share:\n{share.round(3).to_string()}")
    print("\n|AUC - 0.5| of single features:")
    print(single_feature_auc(train, test, RAW_FEATURES).round(3).to_string())

    print("\n== Test day 8 only (history not yet frozen) vs train")
    auc8, share8 = adversarial_auc(train, test[test.day == 8], RAW_FEATURES)
    print(f"AUC {auc8:.3f}; top features: {share8.head(5).round(3).to_dict()}")

    no_user = [f for f in RAW_FEATURES if not f.startswith("user_") and f != "price_vs_user_logcat_median_7d"]
    print(f"\n== Without user history features ({no_user})")
    auc_nu, share_nu = adversarial_auc(train, test, no_user)
    print(f"AUC {auc_nu:.3f}; gain share: {share_nu.round(3).to_dict()}")

    # Control: two neighbouring train days have no frozen history at all.
    # A high AUC here means the classifier recognizes specific users or items
    # (their feature values act as a fingerprint), not a real distribution shift.
    print("\n== Control: train day 3 vs train day 4")
    day3, day4 = train[train.day == 3], train[train.day == 4]
    auc_c, share_c = adversarial_auc(day3, day4, RAW_FEATURES)
    print(f"all features: AUC {auc_c:.3f}; top features: {share_c.head(5).round(3).to_dict()}")
    auc_c_nu, _ = adversarial_auc(day3, day4, no_user)
    print(f"without user history: AUC {auc_c_nu:.3f}")

    print("\n== Single-feature shift: train vs test, next to the day 3 vs day 4 control")
    table = pd.DataFrame({"train_vs_test": single_feature_auc(train, test, RAW_FEATURES),
                          "day3_vs_day4": single_feature_auc(day3, day4, RAW_FEATURES)})
    print(table.sort_values("train_vs_test", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
