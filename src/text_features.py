"""Text features: how well the title matches the query.

Computed once per part (train or test) and cached in cache/text_<part>.parquet,
because lemmatizing millions of titles takes a few minutes.

Features (per row unless noted):
- q_lemmas: number of distinct lemmas in the query (same for the whole search)
- t_tokens, t_chars: title length
- overlap_cnt, overlap_share: how many query lemmas appear in the title, and their share
- title_share: share of title lemmas that appear in the query (short precise titles score high)
- bm25, bm25_rank: BM25 of the title for the query, with document frequencies taken
  over the titles of the same search; and its percentile rank inside the search
- num_share: share of query numbers that appear in the title (NaN if the query has no numbers)
- size_match: tyre-like size "215/60 R16" from the query found in the title (NaN if none in query)
- hidden: the title contains the [скрыто] marker
- char_cos, char_cos_rank: cosine of character 3-5-gram TF-IDF vectors of query and title
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import pymorphy3
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config, data

TOKEN_RE = re.compile(r"[a-zа-я0-9]+")
NUMBER_RE = re.compile(r"\d+")
# 215/60 R16, 215/60r16, 215 60 16: width / profile / rim
SIZE_RE = re.compile(r"(\d{3})\s*[/\\ ]\s*(\d{2})\s*(?:z?r)?\s*(\d{2})")
HIDDEN = "[скрыто]"
BM25_K1, BM25_B = 1.2, 0.75
CHUNK_ROWS = 200_000
TFIDF_FIT_SAMPLE = 300_000

TEXT_FEATURES = ["q_lemmas", "t_tokens", "t_chars", "overlap_cnt", "overlap_share", "title_share",
                 "bm25", "bm25_rank", "num_share", "size_match", "hidden", "char_cos", "char_cos_rank"]

_morph = pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=None)
def lemma(token):
    if token.isdigit():
        return token
    return _morph.parse(token)[0].normal_form


def normalize(text):
    return text.lower().replace("ё", "е") if isinstance(text, str) else ""


def lemmas(text):
    return [lemma(t) for t in TOKEN_RE.findall(text)]


def sizes(text):
    return {"/".join(m) for m in SIZE_RE.findall(text)}


def _search_features(query, titles):
    """All lemma-based features for one search: one query, many titles."""
    q_set = set(lemmas(query))
    q_numbers = set(NUMBER_RE.findall(query))
    q_sizes = sizes(query)
    title_lemmas = [lemmas(t) for t in titles]
    n = len(titles)

    # document frequency of each query lemma among the titles of this search
    doc_freq = {w: 0 for w in q_set}
    for lem in title_lemmas:
        for w in q_set.intersection(lem):
            doc_freq[w] += 1
    idf = {w: np.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in doc_freq.items()}
    avg_len = max(np.mean([len(lem) for lem in title_lemmas]), 1.0)

    rows = np.full((n, 10), np.nan, dtype=np.float32)
    for i, (title, lem) in enumerate(zip(titles, title_lemmas)):
        t_set = set(lem)
        common = q_set & t_set
        bm25 = 0.0
        for w in common:
            tf = lem.count(w)
            bm25 += idf[w] * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * len(lem) / avg_len))
        rows[i, 0] = len(q_set)
        rows[i, 1] = len(lem)
        rows[i, 2] = len(title)
        rows[i, 3] = len(common)
        rows[i, 4] = len(common) / len(q_set) if q_set else np.nan
        rows[i, 5] = len(common) / len(t_set) if t_set else np.nan
        rows[i, 6] = bm25
        if q_numbers:
            rows[i, 7] = len(q_numbers & set(NUMBER_RE.findall(title))) / len(q_numbers)
        if q_sizes:
            rows[i, 8] = float(bool(q_sizes & sizes(title)))
        rows[i, 9] = float(HIDDEN in title)
    return rows


def _char_cosine(queries, titles, vectorizer):
    """Row-wise cosine of TF-IDF vectors, in chunks to keep memory low."""
    result = np.empty(len(titles), dtype=np.float32)
    for start in range(0, len(titles), CHUNK_ROWS):
        end = start + CHUNK_ROWS
        q = vectorizer.transform(queries[start:end])
        t = vectorizer.transform(titles[start:end])
        # TfidfVectorizer rows are L2-normalized, so the dot product is the cosine
        result[start:end] = np.asarray(q.multiply(t).sum(axis=1)).ravel()
    return result


def _fit_vectorizer():
    """Fit character n-gram IDF on a sample of train titles and queries (no labels involved)."""
    train = data.load("train", columns=["query", "title"])
    sample = train.sample(n=TFIDF_FIT_SAMPLE, random_state=config.SEED)
    texts = [normalize(t) for t in pd.concat([sample["title"], train["query"].drop_duplicates()])]
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, dtype=np.float32).fit(texts)


def compute(part, vectorizer):
    df = data.load(part, columns=["query", "title"])
    queries = [normalize(q) for q in df["query"]]
    titles = [normalize(t) for t in df["title"]]
    search_codes = pd.factorize(df["search_id"])[0]  # rows are sorted by search, so groups are contiguous
    starts = np.r_[0, np.flatnonzero(np.diff(search_codes)) + 1, len(df)]

    lemma_rows = np.empty((len(df), 10), dtype=np.float32)
    for a, b in zip(starts[:-1], starts[1:]):
        lemma_rows[a:b] = _search_features(queries[a], titles[a:b])

    out = pd.DataFrame(lemma_rows, columns=["q_lemmas", "t_tokens", "t_chars", "overlap_cnt", "overlap_share",
                                            "title_share", "bm25", "num_share", "size_match", "hidden"])
    out["char_cos"] = _char_cosine(queries, titles, vectorizer)
    out.insert(0, "search_id", df["search_id"].to_numpy())
    out.insert(1, "item_id", df["item_id"].to_numpy())
    by_search = out.groupby("search_id", sort=False)
    out["bm25_rank"] = by_search["bm25"].rank(pct=True).astype("float32")
    out["char_cos_rank"] = by_search["char_cos"].rank(pct=True).astype("float32")
    return out[["search_id", "item_id"] + TEXT_FEATURES]


def load_text_features(part):
    path = config.CACHE_DIR / f"text_{part}.parquet"
    if not path.exists():
        vectorizer = _fit_vectorizer()
        for p in ("train", "test"):  # same vectorizer for both parts
            compute(p, vectorizer).to_parquet(config.CACHE_DIR / f"text_{p}.parquet", index=False)
    return pd.read_parquet(path)


if __name__ == "__main__":
    import time
    start = time.time()
    for p in ("train", "test"):
        print(p, load_text_features(p).describe().T.round(3).to_string())
    print(f"{time.time() - start:.0f} s")
