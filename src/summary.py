"""Compare runs averaged over seeds.

A run "x" trained with --seeds 3 leaves x, x_seed1, x_seed2. Averaging the
per-search NDCG over seeds removes most of the seed noise, and the paired
bootstrap of the difference then shows whether x beats the base.

Run: python -m src.summary NAME BASE [NAME BASE ...]
"""
import sys

import pandas as pd

from src.evaluate import RUNS_DIR, load_per_search
from src.metrics import paired_bootstrap_diff


def seed_names(name):
    names = [name]
    seed = 1
    while (RUNS_DIR / f"{name}_seed{seed}.parquet").exists():
        names.append(f"{name}_seed{seed}")
        seed += 1
    return names


def seed_mean(name):
    """Per-search NDCG averaged over the seeds of a run."""
    return pd.concat([load_per_search(n) for n in seed_names(name)], axis=1).mean(axis=1)


def compare(name, base):
    new, old = seed_mean(name), seed_mean(base)
    low, high, _ = paired_bootstrap_diff(new, old)
    diff = new.mean() - old.mean()
    verdict = "better" if low > 0 else ("worse" if high < 0 else "within noise")
    print(f"{name} ({len(seed_names(name))} seeds) {new.mean():.4f} vs {base} ({len(seed_names(base))} seeds) "
          f"{old.mean():.4f}: {diff:+.4f} [{low:+.4f}, {high:+.4f}] -> {verdict}")
    return diff, low, high


if __name__ == "__main__":
    args = sys.argv[1:]
    for name, base in zip(args[::2], args[1::2]):
        compare(name, base)
