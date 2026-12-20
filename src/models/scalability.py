"""Scalability test (RQ5, processing side): how run time and memory grow with data volume.

For random user samples of increasing size (default 10K, 50K, 100K and all users) it times:
  - feature engineering   (candidates + 25 features for the test target, DuckDB)
  - LightGBM scoring      (all candidates of those users, saved model)
  - item-CF training      (co-purchase similarity, top 10,000 products)
and records the process's peak memory (needs psutil).

Outputs: reports/scalability.csv, reports/figures/13_scalability.png

Usage:
  python -m src.models.scalability
  python -m src.models.scalability --sizes 10000 50000      # quicker
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.features.build_features as bf
from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, ROOT
from src.models.cf import ItemCF, build_matrix
from src.models.train import FEATURES

def mem_mb() -> float:
    """Peak memory of this process so far, in MB (Windows: peak working set; Linux/macOS: max RSS).
    Peaks only grow, so run sizes from small to large (the default)."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        if hasattr(info, "peak_wset"):
            return info.peak_wset / 1e6
    except ImportError:
        pass
    try:
        import resource, sys
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1e6 if sys.platform == "darwin" else r / 1e3
    except Exception:
        return float("nan")

P = lambda n: (PROCESSED_DIR / f"{n}.parquet").as_posix()  # noqa: E731


def run_size(n_users, all_users, model, tmp: Path) -> dict:
    rng = np.random.default_rng(RANDOM_SEED)
    users = all_users if n_users >= len(all_users) else rng.choice(all_users, n_users, replace=False)
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute(f"SET temp_directory='{(tmp / 'duck').as_posix()}'")
    con.register("sample_users_df", pd.DataFrame({"user_id": users}))
    con.execute("CREATE TABLE sample_users AS SELECT * FROM sample_users_df")
    con.execute(f"CREATE VIEW orders AS SELECT o.* FROM '{P('orders_clean')}' o JOIN sample_users USING (user_id)")
    con.execute(f"CREATE VIEW op AS SELECT o.* FROM '{P('order_products_clean')}' o JOIN sample_users USING (user_id)")
    n_items = con.execute("SELECT COUNT(*) FROM op").fetchone()[0]

    original = bf._p
    bf._p = lambda name: (tmp / f"{name}.parquet").as_posix()       # write into a temp folder
    try:
        t0 = time.perf_counter(); bf.build("test", con); t_feat = time.perf_counter() - t0
    finally:
        bf._p = original

    f = pd.read_parquet(tmp / "features_test.parquet", columns=FEATURES)
    t0 = time.perf_counter(); model.predict(f.astype("float32")); t_score = time.perf_counter() - t0
    n_cand = len(f); del f

    pairs = con.execute("""SELECT user_id, product_id, COUNT(*)::INT AS n FROM op
                           WHERE split IN ('history','val') GROUP BY 1, 2""").df()
    items = pairs.groupby("product_id")["n"].sum().nlargest(10000).index.to_numpy()
    X = build_matrix(pairs, np.sort(pairs.user_id.unique()), items)
    t0 = time.perf_counter(); ItemCF().fit(X); t_cf = time.perf_counter() - t0
    con.close()

    row = {"users": len(users), "purchased_items": n_items, "candidates": n_cand,
           "feature_engineering_s": t_feat, "lightgbm_scoring_s": t_score, "item_cf_training_s": t_cf,
           "scoring_candidates_per_s": n_cand / t_score, "peak_memory_mb": mem_mb()}
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10000, 50000, 100000, 10**9])
    args = ap.parse_args()
    all_users = duckdb.sql(f"SELECT DISTINCT user_id FROM '{P('orders_clean')}' ORDER BY 1").df()["user_id"].to_numpy()
    model = lgb.Booster(model_file=str(MODELS_DIR / "lgbm.txt"))
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for n in args.sizes:
            rows.append(run_size(n, all_users, model, Path(d)))
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports" / "scalability.csv", index=False)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, lab, c in (("feature_engineering_s", "feature engineering", "#2E7D4F"),
                        ("item_cf_training_s", "item-CF training", "#C8611F"),
                        ("lightgbm_scoring_s", "LightGBM scoring", "#4E79A7")):
        ax.plot(res["users"], res[col], marker="o", label=lab, color=c)
    ax.set_xlabel("number of customers"); ax.set_ylabel("seconds")
    ax.set_title("Processing time vs data volume"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "13_scalability.png", dpi=150)
    pd.set_option("display.width", 200)
    print("\n", res.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
