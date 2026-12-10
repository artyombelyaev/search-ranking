"""Append every validation run to experiments/results.csv."""
import csv
import json
import subprocess
from datetime import datetime

from src import config

FIELDS = ["time", "git_hash", "name", "description", "split", "frozen_history",
          "n_features", "params", "best_iteration", "val_ndcg", "ci_low", "ci_high",
          "ndcg_by_day", "diff_vs_base", "diff_ci_low", "diff_ci_high", "base_name",
          "train_seconds"]


def git_hash():
    """Short commit hash; '+dirty' if there are uncommitted changes in tracked files."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=config.REPO_DIR, capture_output=True, text=True).stdout.strip()
    commit = run("rev-parse", "--short", "HEAD") or "no-commit"
    # the log itself changes with every run, so it does not count as a code change
    dirty = run("status", "--porcelain", "--untracked-files=no", "--", ".", ":!experiments/results.csv")
    return commit + ("+dirty" if dirty else "")


def log_run(**values):
    """Write one row. Unknown keys are an error, missing keys are left empty."""
    unknown = set(values) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown result fields: {unknown}")
    row = {"time": datetime.now().isoformat(timespec="seconds"), "git_hash": git_hash(), **values}
    for key in ("params", "ndcg_by_day"):
        if key in row and not isinstance(row[key], str):
            row[key] = json.dumps(row[key], sort_keys=True)
    for key, value in row.items():
        if isinstance(value, float):
            row[key] = round(value, 5)

    config.EXPERIMENTS_DIR.mkdir(exist_ok=True)
    is_new = not config.RESULTS_PATH.exists()
    with config.RESULTS_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row
