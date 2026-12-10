"""Semantic similarity of query and title with a small sentence-embedding model.

Lemma and character features only see shared words or letters. An embedding
model also matches synonyms and translations ("white" ~ "белые",
"резина" ~ "шина").

Model: sergeyzh/rubert-tiny-turbo (29M parameters, 312-dim vectors). On this
machine it encodes ~2 250 titles/s on CPU, so all ~2.35M unique titles take
~17 minutes; multilingual-e5-small did ~180 titles/s (3.5 hours).

The full title-embedding matrix would take ~3 GB, so unique titles are encoded
in chunks and only the cosine with the row's query is kept.
Result is cached in cache/emb_<part>.parquet.

Run: python -m src.embeddings
"""
import time

import numpy as np
import pandas as pd

from src import config, data

MODEL_NAME = "sergeyzh/rubert-tiny-turbo"
CHUNK_TITLES = 100_000
BATCH_SIZE = 256


def _encode(model, texts):
    return model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def compute(part, model):
    df = data.load(part, columns=["query", "title"])
    query_codes, queries = pd.factorize(df["query"].fillna(""))
    title_codes, titles = pd.factorize(df["title"].fillna(""))
    query_emb = _encode(model, list(queries))

    cosine = np.empty(len(df), dtype=np.float32)
    # rows ordered by title code, so each chunk of titles is a contiguous slice of rows
    order = np.argsort(title_codes, kind="stable")
    sorted_codes = title_codes[order]
    for start in range(0, len(titles), CHUNK_TITLES):
        end = min(start + CHUNK_TITLES, len(titles))
        title_emb = _encode(model, list(titles[start:end]))
        lo, hi = np.searchsorted(sorted_codes, [start, end])
        rows = order[lo:hi]
        # vectors are L2-normalized, so the dot product is the cosine
        cosine[rows] = np.einsum("ij,ij->i", title_emb[title_codes[rows] - start], query_emb[query_codes[rows]])
        print(f"  {part}: {end:,}/{len(titles):,} titles", flush=True)

    out = pd.DataFrame({"search_id": df["search_id"].to_numpy(), "item_id": df["item_id"].to_numpy(),
                        "emb_cos": cosine})
    out["emb_cos_rank"] = out.groupby("search_id", sort=False)["emb_cos"].rank(pct=True).astype("float32")
    return out


def load_embedding_features(part):
    path = config.CACHE_DIR / f"emb_{part}.parquet"
    if not path.exists():
        from sentence_transformers import SentenceTransformer  # heavy import, only when building the cache

        model = SentenceTransformer(MODEL_NAME, device="cpu")
        compute(part, model).to_parquet(path, index=False)
    return pd.read_parquet(path)


if __name__ == "__main__":
    for p in ("train", "test"):
        start = time.time()
        print(p, load_embedding_features(p)["emb_cos"].describe().round(3).to_dict(), f"{time.time() - start:.0f} s")
