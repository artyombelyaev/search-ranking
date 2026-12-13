"""The title among its neighbours in the same search.

For every row (cached in cache/neighbors_<part>.parquet):
- title_dup_count: how many items of the search have exactly the same title;
- title_cos_to_search: mean character 3-5-gram TF-IDF cosine of the title to the
  other titles of the search (a typical title or an odd one);
- log_title_len_minus_median: title length relative to the median of the search;
- size_conflict: the query has a tyre size and the title has only other sizes
  (1), the title has the size or no size at all (0), no size in the query (NaN).

No target is used; everything is computed inside one search.
"""
import numpy as np
import pandas as pd

from src import config, data
from src.text_features import _fit_vectorizer, normalize, sizes

NEIGHBOR_FEATURES = ["title_dup_count", "title_cos_to_search", "log_title_len_minus_median", "size_conflict"]
CHUNK_ROWS = 200_000


def _cache_path(part):
    return config.CACHE_DIR / f"neighbors_{part}.parquet"


def _mean_cos_to_others(titles, search_codes, vectorizer):
    """For each title: mean cosine to the other titles of its search.

    Rows of the TF-IDF matrix are L2-normalized, so T @ T.T inside a search is
    the matrix of cosines (at most 100 x 100). Chunks are cut at search
    boundaries so that each search is in one chunk.
    """
    result = np.full(len(titles), np.nan, dtype=np.float32)
    starts = np.r_[0, np.flatnonzero(np.diff(search_codes)) + 1, len(titles)]
    chunk_starts = starts[::max(1, len(starts) * CHUNK_ROWS // max(len(titles), 1))]
    bounds = np.unique(np.r_[chunk_starts, len(titles)])
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = vectorizer.transform(titles[a:b]).tocsr()
        inner = starts[(starts >= a) & (starts <= b)] - a
        for s0, s1 in zip(inner[:-1], inner[1:]):
            n = s1 - s0
            if n < 2:
                continue
            block = t[s0:s1]
            cos = (block @ block.T).toarray()
            result[a + s0:a + s1] = (cos.sum(axis=1) - cos.diagonal()) / (n - 1)
    return result


def _size_conflict(query, title):
    q_sizes = sizes(query)
    if not q_sizes:
        return np.nan
    t_sizes = sizes(title)
    return float(bool(t_sizes) and not (q_sizes & t_sizes))


def compute(part, vectorizer):
    df = data.load(part, columns=["query", "title"])
    queries = [normalize(q) for q in df["query"]]
    titles = [normalize(t) for t in df["title"]]
    search_codes = pd.factorize(df["search_id"])[0]  # rows are sorted by search

    out = pd.DataFrame({"search_id": df["search_id"].to_numpy(), "item_id": df["item_id"].to_numpy(),
                        "title_norm": titles})
    out["title_dup_count"] = out.groupby(["search_id", "title_norm"])["item_id"].transform("size")
    out["title_cos_to_search"] = _mean_cos_to_others(titles, search_codes, vectorizer)
    log_len = np.log1p(out["title_norm"].str.len())
    out["log_title_len_minus_median"] = log_len - log_len.groupby(out["search_id"]).transform("median")
    out["size_conflict"] = [_size_conflict(q, t) for q, t in zip(queries, titles)]
    out = out[["search_id", "item_id"] + NEIGHBOR_FEATURES]
    for col in NEIGHBOR_FEATURES:
        out[col] = out[col].astype("float32")
    return out


def load_neighbor_features(part):
    path = _cache_path(part)
    if not path.exists():
        vectorizer = _fit_vectorizer()  # the same character TF-IDF as in src/text_features.py
        for p in ("train", "test"):
            compute(p, vectorizer).to_parquet(_cache_path(p), index=False)
    return pd.read_parquet(path)


if __name__ == "__main__":
    for p in ("train", "test"):
        print(p, "\n", load_neighbor_features(p)[NEIGHBOR_FEATURES].describe().round(3).to_string())
