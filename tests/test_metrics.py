"""Hand-computed checks of NDCG@10. Run: python -m pytest tests/"""
import numpy as np
import pytest

from src.metrics import ndcg, ndcg_per_search


def test_perfect_order_is_one():
    # contact (3) first, open (1) second: ideal order
    assert ndcg(["s"] * 3, ["a", "b", "c"], [3, 1, 0], [0.9, 0.5, 0.1]) == pytest.approx(1.0)


def test_linear_gain_not_exponential():
    # open first, contact second
    # DCG = 1/log2(2) + 3/log2(3); IDCG = 3/log2(2) + 1/log2(3)
    expected = (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3))
    assert ndcg(["s"] * 3, ["a", "b", "c"], [1, 3, 0], [0.9, 0.5, 0.1]) == pytest.approx(expected)


def test_ties_put_smaller_item_id_first():
    # equal scores: "a" < "b" lexicographically, so "a" (target 0) goes first
    # and the clicked "b" lands on position 2
    result = ndcg(["s", "s"], ["b", "a"], [1, 0], [0.5, 0.5])
    assert result == pytest.approx(1 / np.log2(3))


def test_only_top_10_counts():
    # the only clicked item is ranked 11th: zero gain
    items = [f"i{n:02d}" for n in range(11)]
    targets = [0] * 10 + [1]
    scores = list(range(11, 0, -1))  # descending, so i10 is last
    assert ndcg(["s"] * 11, items, targets, scores) == pytest.approx(0.0)


def test_searches_without_actions_are_skipped():
    per_search = ndcg_per_search(["s1", "s1", "s2", "s2"], ["a", "b", "a", "b"],
                                 [1, 0, 0, 0], [0.1, 0.9, 0.5, 0.5])
    assert list(per_search.index) == ["s1"]
    assert per_search.iloc[0] == pytest.approx(1 / np.log2(3))


def test_row_order_does_not_matter():
    search = ["s1", "s2", "s1", "s2", "s1"]
    items = ["c", "a", "a", "b", "b"]
    target = [1, 3, 0, 0, 3]
    score = [0.2, 0.1, 0.2, 0.7, 0.3]
    perm = [4, 2, 0, 3, 1]
    shuffled = [[x[i] for i in perm] for x in (search, items, target, score)]
    assert ndcg(search, items, target, score) == pytest.approx(ndcg(*shuffled))
