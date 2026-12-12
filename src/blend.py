"""Blend two rankers by averaging their ranks inside each search.

Scores of LightGBM and CatBoost live on different scales, so we first turn each
model's scores into a percentile rank inside the search (0..1) and then take
w * rank_a + (1 - w) * rank_b. Seed i of model A is blended with seed i of
model B, so a blend has as many seeds as the models.

Choosing w on the same validation where we measure it is slightly optimistic;
with a grid of three values the effect is small.

Run: python -m src.blend RUN_A RUN_B BASE [w ...]
  e.g. python -m src.blend lgb_ref cb lgb_ref 0.3 0.5 0.7
"""
import sys

from src.evaluate import load_scores, log_scores
from src.summary import compare, seed_names


def rank_in_search(frame):
    return frame.groupby("search_id", sort=False)["score"].rank(pct=True)


def blend(run_a, run_b, weight):
    a, b = load_scores(run_a), load_scores(run_b)
    merged = a.merge(b[["search_id", "item_id", "score"]], on=["search_id", "item_id"],
                     suffixes=("", "_b"), validate="one_to_one")
    assert len(merged) == len(a) == len(b), "the two runs scored different validation rows"
    rank_a = rank_in_search(merged)
    rank_b = rank_in_search(merged.assign(score=merged["score_b"]))
    return merged, weight * rank_a + (1 - weight) * rank_b


def main():
    run_a, run_b, base, *weights = sys.argv[1:]
    for weight in [float(w) for w in weights or ["0.5"]]:
        name = f"blend_{run_a}_{run_b}_w{int(round(weight * 100)):02d}"
        for i, (a, b) in enumerate(zip(seed_names(run_a), seed_names(run_b))):
            seed_name = name if i == 0 else f"{name}_seed{i}"
            frame, scores = blend(a, b, weight)
            log_scores(seed_name, f"rank blend inside search: {weight} * {a} + {1 - weight:.1f} * {b}",
                       frame, scores.to_numpy(), "main", True)
        compare(name, base)


if __name__ == "__main__":
    main()
