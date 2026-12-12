"""How does CatBoost YetiRank treat the labels 0/1/3?

The CatBoost docs do not say how YetiRank (mode Classic) turns labels into
pair weights. We check it empirically on the main split, one seed each:
  cb_gain_linear - labels as they are (0/1/3)
  cb_gain_exp    - labels 0/1/7 in training, i.e. the 2^t - 1 gain; if YetiRank
                   uses labels linearly, this over-weights contacts as LightGBM's
                   default label_gain would
  cb_mode_ndcg   - YetiRank with mode=NDCG and linear gain (dcg_type=Base),
                   an explicit form of our metric
Validation labels and the metric stay 0/1/3 in all runs.

Run: python -m src.check_catboost
"""
from src.evaluate import prepare_split, run_model

GROUPS = ("raw", "search_item", "text")
CAT = ("category",)


def main():
    train_part, val_part, features = prepare_split("main", frozen=True, groups=GROUPS)
    run_model("cb_gain_linear", "CatBoost YetiRank Classic, labels 0/1/3", train_part, val_part, features,
              base_name="p_l7", model_type="catboost", cat_features=CAT)

    exp_train = train_part.assign(target=train_part["target"].replace({3: 7}))
    run_model("cb_gain_exp", "CatBoost YetiRank Classic, training labels 0/1/7 (exponential gain)",
              exp_train, val_part, features, base_name="cb_gain_linear", model_type="catboost", cat_features=CAT)
    del exp_train

    run_model("cb_mode_ndcg", "CatBoost YetiRank mode=NDCG, dcg_type=Base, labels 0/1/3", train_part, val_part,
              features, base_name="cb_gain_linear", model_type="catboost", cat_features=CAT,
              params={"loss_function": "YetiRank:mode=NDCG;dcg_type=Base;dcg_denominator=LogPosition"})


if __name__ == "__main__":
    main()
