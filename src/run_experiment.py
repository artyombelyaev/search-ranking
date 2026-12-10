"""Run one validation experiment from the command line and log it.

Example:
  python -m src.run_experiment --name search_pctr --groups raw,search_pctr \
      --base raw_main_frozen --stress --description "pctr relative to the search"

--stress also scores the model on validation with the history frozen 4 extra
days (like the last test day) and logs it as <name>_stress4 against <name>.
"""
import argparse
import json

from src import data
from src.evaluate import log_scores, run_lgb
from src.features import TEXT_GROUPS, build_features
from src.validation import SPLITS, freeze_history, split

STRESS_DAYS = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--groups", default="raw", help="comma-separated feature groups")
    parser.add_argument("--drop", default="", help="comma-separated features to leave out")
    parser.add_argument("--params", default="{}", help="JSON with LightGBM params to override")
    parser.add_argument("--base", default=None, help="earlier run to compare with (paired bootstrap)")
    parser.add_argument("--seeds", type=int, default=1, help="extra runs with seeds 1..N-1")
    parser.add_argument("--split", default="main", choices=list(SPLITS))
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()

    groups = args.groups.split(",")
    params = json.loads(args.params)
    df = data.load("train", text=any(g in TEXT_GROUPS for g in groups))
    train_raw, val_raw = split(df, args.split)
    del df
    first_val_day = min(SPLITS[args.split][1])

    train_part, features = build_features(train_raw, groups)
    val_part, _ = build_features(freeze_history(val_raw, first_val_day), groups)
    drop = set(filter(None, args.drop.split(",")))
    features = [f for f in features if f not in drop]
    print(f"{len(features)} features: {features}")

    description = f"{args.description} | groups={args.groups}" + (f" drop={args.drop}" if drop else "")
    model, _ = run_lgb(args.name, description, train_part, val_part, features,
                       split_name=args.split, params=params, base_name=args.base)
    for seed in range(1, args.seeds):
        run_lgb(f"{args.name}_seed{seed}", f"{description} | seed {seed}", train_part, val_part, features,
                split_name=args.split, params={**params, "seed": seed}, base_name=args.name)

    if args.stress:
        stressed, _ = build_features(freeze_history(val_raw, first_val_day, extra_days=STRESS_DAYS), groups)
        scores = model.predict(stressed[features], num_iteration=model.best_iteration)
        log_scores(f"{args.name}_stress{STRESS_DAYS}", f"{description} | history frozen {STRESS_DAYS} extra days",
                   stressed, scores, args.split, True, base_name=args.name)


if __name__ == "__main__":
    main()
