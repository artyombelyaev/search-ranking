"""NDCG@10 exactly as in the competition rules, plus bootstrap confidence intervals.

Rules:
- items are sorted by score descending; on ties the lexicographically smaller
  item_id goes first;
- gain is linear: an item at position i (from 1) adds target / log2(i + 1);
- DCG is divided by the DCG of the ideal order (targets sorted descending);
- the mean is taken only over searches with at least one target > 0.
"""
import numpy as np
import pandas as pd

from src.config import NDCG_K, SEED


def _dcg_by_group(group, order, gains, k):
    """Sum of gain / log2(pos + 1) over the top-k of each group, given a sort order."""
    group_sorted = group[order]
    gains_sorted = gains[order]
    # position inside the group: index minus the index where the group starts
    starts = np.r_[0, np.flatnonzero(np.diff(group_sorted)) + 1]
    sizes = np.diff(np.r_[starts, len(group_sorted)])
    position = np.arange(len(group_sorted)) - np.repeat(starts, sizes)  # 0-based
    in_top = position < k
    discounted = gains_sorted[in_top] / np.log2(position[in_top] + 2)
    return np.bincount(group_sorted[in_top], weights=discounted, minlength=group.max() + 1)


def ndcg_per_search(search_id, item_id, target, score, k=NDCG_K):
    """NDCG@k for every search with at least one action.

    Returns a Series indexed by search_id. Inputs can be in any row order.
    """
    group, search_names = pd.factorize(pd.Series(search_id))
    # factorize(sort=True) gives codes in lexicographic order of item_id,
    # which we use as the tie-breaker
    item_rank, _ = pd.factorize(pd.Series(item_id), sort=True)
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)

    # np.lexsort sorts by the LAST key first: group, then -score, then item_id
    model_order = np.lexsort((item_rank, -score, group))
    ideal_order = np.lexsort((-target, group))
    dcg = _dcg_by_group(group, model_order, target, k)
    idcg = _dcg_by_group(group, ideal_order, target, k)

    has_action = idcg > 0
    return pd.Series(dcg[has_action] / idcg[has_action], index=search_names[has_action], name="ndcg")


def ndcg(search_id, item_id, target, score, k=NDCG_K):
    """Mean NDCG@k over searches with at least one action."""
    return float(ndcg_per_search(search_id, item_id, target, score, k).mean())


def bootstrap_ci(per_search, n_boot=1000, alpha=0.05, seed=SEED):
    """Percentile CI of the mean, resampling searches with replacement."""
    values = np.asarray(per_search, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = values[rng.integers(0, len(values), len(values))].mean()
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high), float(means.std())


def paired_bootstrap_diff(per_search_new, per_search_base, n_boot=1000, alpha=0.05, seed=SEED):
    """CI of (new - base) when both models are scored on the same searches.

    Both models see the same easy and hard searches, so their scores move together.
    Resampling the per-search difference removes this shared noise, and the CI of
    the difference is much narrower than the CI of each score alone.
    """
    new, base = pd.Series(per_search_new).align(pd.Series(per_search_base), join="inner")
    return bootstrap_ci(new.to_numpy() - base.to_numpy(), n_boot, alpha, seed)
