"""Cross-encoder for the pair (query, title), used only in a rank blend with CatBoost.

Unlike src/embeddings.py, which encodes the query and the title separately and
compares two vectors, a cross-encoder reads "query [SEP] title" together, so
attention can match words of the query with words of the title directly.

Model: rubert-tiny-turbo with a fresh one-number head, fine-tuned for one epoch
on days 0-2: every row with an action plus ~4 random rows without one from the
same search. Label: action or not (target > 0) with a logistic loss. Contacts
are 0.05% of rows, too few to teach the model the 1 vs 3 difference, and the
blend uses only the order inside a search anyway.

The same model (trained on days 0-2) scores validation days 3-4 and test.
On validation only searches with an action are scored: the metric ignores the rest.

Steps (one at a time, the machine has 8 GB):
  python -m src.cross_encoder bench        # speed on ~2000 pairs, estimate of the total time
  python -m src.cross_encoder train        # fine-tune and save to cache/cross_encoder/
  python -m src.cross_encoder score val    # cache/runs/ce_scores.parquet
  python -m src.cross_encoder score test   # cache/ce_test_scores.parquet
  python -m src.cross_encoder blend        # rank blend with cb on validation, weights 0.1/0.2/0.3
  python -m src.cross_encoder stress W     # the blend with weight W on validation frozen 4 extra days
  python -m src.cross_encoder submit W N   # blend with weight W on test -> submissions/attempt_NN-top10.txt
"""
import sys
import time

import numpy as np
import pandas as pd

from src import config, data
from src.text_features import normalize

MODEL_NAME = "sergeyzh/rubert-tiny-turbo"
MODEL_DIR = config.CACHE_DIR / "cross_encoder"
TEST_SCORES_PATH = config.CACHE_DIR / "ce_test_scores.parquet"
TRAIN_DAYS = (0, 1, 2)
VAL_DAYS = (3, 4)
MAX_LENGTH = 48
NEG_PER_POS = 4
TRAIN_BATCH = 64
SCORE_BATCH = 512
LEARNING_RATE = 1e-4
WARMUP_SHARE = 0.1


def _device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def training_pairs(df, seed=config.SEED):
    """All rows with an action plus up to NEG_PER_POS random rows without one per positive, same search."""
    rng = np.random.default_rng(seed)
    df = df[df.groupby("search_id", sort=False)["target"].transform("max") > 0]
    pos = df[df["target"] > 0]
    neg = df[df["target"] == 0]
    n_pos = pos.groupby("search_id").size()
    neg = neg.assign(r=rng.random(len(neg))).sort_values(["search_id", "r"])
    neg = neg[neg.groupby("search_id").cumcount() < neg["search_id"].map(n_pos) * NEG_PER_POS]
    pairs = pd.concat([pos, neg.drop(columns="r")])
    pairs = pairs.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return pairs, (pairs["target"] > 0).astype("float32").to_numpy()


def _texts(df):
    return [normalize(q) for q in df["query"]], [normalize(t) for t in df["title"]]


def _load_model(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
    return tokenizer, model.to(_device())


def fit(queries, titles, labels, tokenizer, model):
    import torch

    torch.manual_seed(config.SEED)
    device = model.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    n_steps = (len(labels) + TRAIN_BATCH - 1) // TRAIN_BATCH
    warmup = max(1, int(n_steps * WARMUP_SHARE))
    # linear warm-up, then linear decay to zero
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (n_steps - step) / (n_steps - warmup))))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    start = time.time()
    for step, a in enumerate(range(0, len(labels), TRAIN_BATCH)):
        b = a + TRAIN_BATCH
        batch = tokenizer(queries[a:b], titles[a:b], truncation=True, max_length=MAX_LENGTH, padding=True,
                          return_tensors="pt").to(device)
        logits = model(**batch).logits.squeeze(-1)
        loss = loss_fn(logits, torch.tensor(labels[a:b], device=device))
        loss.backward()
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        if step % 200 == 0:
            print(f"step {step}/{n_steps} loss {loss.item():.4f} {time.time() - start:.0f} s", flush=True)
    model.eval()
    return model


def score(queries, titles, tokenizer, model):
    import torch

    out = np.empty(len(queries), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(queries), SCORE_BATCH):
            b = a + SCORE_BATCH
            batch = tokenizer(queries[a:b], titles[a:b], truncation=True, max_length=MAX_LENGTH, padding=True,
                              return_tensors="pt").to(model.device)
            out[a:b] = model(**batch).logits.squeeze(-1).float().cpu().numpy()
    return out


def _train_part():
    df = data.load("train", text=True)
    return df[df["day"].isin(TRAIN_DAYS)].reset_index(drop=True)


def bench(n=2000):
    df = _train_part()
    pairs, labels = training_pairs(df)
    val = data.load("train", columns=["day", "target"])
    val = val[val["day"].isin(VAL_DAYS)]
    n_val = int((val.groupby("search_id")["target"].transform("max") > 0).sum())
    n_test = len(data.load("test", columns=["day"]))
    del df, val

    tokenizer, model = _load_model(MODEL_NAME)
    q, t = _texts(pairs.iloc[:n])
    start = time.time()
    fit(q, t, labels[:n], tokenizer, model)
    train_per_pair = (time.time() - start) / n
    start = time.time()
    score(q, t, tokenizer, model)
    score_per_pair = (time.time() - start) / n
    total = train_per_pair * len(labels) + score_per_pair * (n_val + n_test)
    print(f"device {model.device}; training pairs {len(labels)} ({labels.mean():.1%} positive); "
          f"val rows {n_val}; test rows {n_test}")
    print(f"train {1 / train_per_pair:.0f} pairs/s, score {1 / score_per_pair:.0f} pairs/s; "
          f"estimate: train {train_per_pair * len(labels) / 60:.0f} min, val {score_per_pair * n_val / 60:.0f} min, "
          f"test {score_per_pair * n_test / 60:.0f} min, total {total / 60:.0f} min")


def train():
    df = _train_part()
    pairs, labels = training_pairs(df)
    del df
    print(f"training pairs {len(labels)}, positive {labels.mean():.1%}")
    tokenizer, model = _load_model(MODEL_NAME)
    q, t = _texts(pairs)
    fit(q, t, labels, tokenizer, model)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)


def score_part(part):
    tokenizer, model = _load_model(MODEL_DIR)
    if part == "val":
        df = data.load("train", text=True)
        df = df[df["day"].isin(VAL_DAYS)]
        df = df[df.groupby("search_id")["target"].transform("max") > 0].reset_index(drop=True)
    else:
        df = data.load("test", text=True)
    q, t = _texts(df)
    start = time.time()
    scores = score(q, t, tokenizer, model)
    print(f"scored {len(df)} rows in {time.time() - start:.0f} s")
    keep = ["search_id", "item_id", "day"] + (["target"] if part == "val" else [])
    out = df[keep].assign(score=scores)
    if part == "val":  # same layout as the validation scores of other runs, for the blend
        from src.evaluate import RUNS_DIR
        out.to_parquet(RUNS_DIR / "ce_scores.parquet", index=False)
    else:
        out.to_parquet(TEST_SCORES_PATH, index=False)


BLEND_WEIGHTS = (0.1, 0.2, 0.3)
CB_RUN = "cb"  # CatBoost runs with saved validation scores: cb, cb_seed1, cb_seed2
CB_STRESS_RUN = "cb_ss_stress4"  # cb (seed 42) scored on validation frozen 4 extra days


def rank_blend(cb_scores, ce_scores, weight):
    """weight * rank of the cross-encoder + (1 - weight) * rank of CatBoost, ranks inside the search.

    Only rows scored by both are kept: on validation the cross-encoder scores
    the searches with an action, which are the only ones the metric uses.
    """
    merged = cb_scores.merge(ce_scores[["search_id", "item_id", "score"]], on=["search_id", "item_id"],
                             suffixes=("", "_ce"), validate="one_to_one")
    by_search = merged.groupby("search_id", sort=False)
    blended = weight * by_search["score_ce"].rank(pct=True) + (1 - weight) * by_search["score"].rank(pct=True)
    return merged, blended.to_numpy()


def _blend_name(weight):
    return f"blend_cb_ce_w{int(round(weight * 100)):02d}"


def blend_validation():
    from src.evaluate import load_scores, log_scores
    from src.summary import compare, seed_names

    ce = load_scores("ce")
    log_scores("ce", "cross-encoder alone (rubert-tiny-turbo, days 0-2, one seed)", ce, ce["score"].to_numpy(),
               "main", True, base_name=CB_RUN)
    for weight in BLEND_WEIGHTS:
        name = _blend_name(weight)
        # the cross-encoder has one seed; it is blended with each of the three CatBoost seeds
        for i, cb_run in enumerate(seed_names(CB_RUN)):
            frame, scores = rank_blend(load_scores(cb_run), ce, weight)
            log_scores(name if i == 0 else f"{name}_seed{i}",
                       f"rank blend: {weight} * cross-encoder (one seed) + {1 - weight:.1f} * {cb_run}",
                       frame, scores, "main", True, base_name=cb_run)
        compare(name, CB_RUN)


def blend_stress(weight):
    from src.evaluate import load_scores, log_scores

    # the cross-encoder reads only text, so its scores do not change when the history is frozen
    frame, scores = rank_blend(load_scores(CB_STRESS_RUN), load_scores("ce"), weight)
    log_scores(f"{_blend_name(weight)}_stress4", f"blend w={weight} on validation frozen 4 extra days",
               frame, scores, "main", True, base_name=_blend_name(weight))


def submit(weight, attempt):
    import subprocess

    from src.make_submission import validate_submission

    packed = config.SUBMISSIONS_DIR / f"attempt_{attempt:02d}-top10.txt"
    full = config.SUBMISSIONS_DIR / f"submission_{attempt:02d}.csv"
    if packed.exists():
        sys.exit(f"{packed} already exists")
    cb = pd.read_csv(config.SUBMISSIONS_DIR / "submission_02.csv", dtype={"search_id": "string", "item_id": "string"})
    ce = pd.read_parquet(TEST_SCORES_PATH)
    frame, scores = rank_blend(cb, ce, weight)
    submission = pd.DataFrame({"search_id": frame["search_id"], "item_id": frame["item_id"], "score": scores})
    validate_submission(submission)
    submission.to_csv(full, index=False)
    subprocess.run([sys.executable, str(config.PACK_SCRIPT_PATH), str(full), "--candidates", str(config.TEST_PATH),
                    "--output", str(packed)], check=True)
    print(f"done: {packed}")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "bench":
        bench()
    elif step == "train":
        train()
    elif step == "score":
        score_part(sys.argv[2])
    elif step == "blend":
        blend_validation()
    elif step == "stress":
        blend_stress(float(sys.argv[2]))
    elif step == "submit":
        submit(float(sys.argv[2]), int(sys.argv[3]))
