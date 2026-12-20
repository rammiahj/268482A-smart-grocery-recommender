"""Evaluate collaborative filtering and association rules against baselines (RQ3), and a
hybrid shopping list that combines them with the LightGBM replenishment model.

Target: each customer's TEST order (last order). Everything used to build the models comes
from history + val orders only, so nothing from the test orders leaks in.

Part A: new-item recommendation (the ≈41% of a next order that was never bought before)
  Methods: popularity (global top sellers not yet bought), item-based CF, SVD matrix
  factorisation, ALS (if `implicit` is installed), association rules (FP-Growth).
  Metrics on users whose test order has >=1 new item: Precision@K, Recall@K, HitRate@K
  (K = 5, 10, 20), where Recall uses only the NEW items in the order; catalog coverage@10.

Part B: hybrid shopping list (RQ3/RQ4)
  List length K = the user's average basket size. The top (K - n_new) slots come from
  LightGBM replenishment scores, n_new = round(f x K) slots from the best new-item method.
  f is chosen on a separate group of TUNING users; results are reported on disjoint
  EVALUATION users. Metrics on the whole basket: Precision, Recall, F1, HitRate, new items found.

Users are sampled (default 20,000 evaluation + 10,000 tuning) to keep run time reasonable.

Outputs (reports/):
  recommenders_new_items.csv   Part A metrics (evaluation users)
  hybrid_test.csv              Part B metrics for every f (tuning and evaluation users)
  association_rules_top.csv    top rules by lift, with product names
  association_mining.csv       FP-Growth vs Apriori run time and counts
Artefacts (models/): item_cf_similarity.npz, item_index.parquet, association_rules.parquet

Usage:
  python -m src.models.run_recommenders
  python -m src.models.run_recommenders --eval-users 5000 --tune-users 2000   # quicker
"""
from __future__ import annotations

import argparse
import time

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, ROOT
from src.models.assoc import RuleRecommender, basket_frame, mine
from src.models.cf import ALSMF, SVDMF, ItemCF, build_matrix, top_new

KS = (5, 10, 20)
P = lambda n: (PROCESSED_DIR / f"{n}.parquet").as_posix()  # noqa: E731


# ---------------------------------------------------------------- metrics
def new_item_metrics(recs: dict, truth_new: dict, users, n_catalog: int) -> dict:
    users = [u for u in users if truth_new.get(u)]
    out = {"users_with_new_items": len(users)}
    for k in KS:
        p = r = h = 0.0
        for u in users:
            hit = len(set(recs.get(u, [])[:k]) & truth_new[u])
            p += hit / k
            r += hit / len(truth_new[u])
            h += hit > 0
        n = max(len(users), 1)
        out.update({f"precision@{k}": p / n, f"recall@{k}": r / n, f"hit_rate@{k}": h / n})
    shown = set()
    for u in users:
        shown.update(recs.get(u, [])[:10])
    out["catalog_coverage@10"] = len(shown) / n_catalog
    return out


def list_metrics(lists: dict, truth: dict, truth_new: dict, users) -> dict:
    p = r = f = h = new_found = 0.0
    for u in users:
        L, T = lists.get(u, []), truth[u]
        hit = len(set(L) & T)
        pu = hit / max(len(L), 1)
        ru = hit / len(T)
        p += pu; r += ru; h += hit > 0
        f += 2 * pu * ru / (pu + ru) if hit else 0.0
        new_found += len(set(L) & truth_new.get(u, set()))
    n = len(users)
    return {"precision": p / n, "recall": r / n, "f1": f / n, "hit_rate": h / n, "new_items_found_per_user": new_found / n}


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-users", type=int, default=20000)
    ap.add_argument("--tune-users", type=int, default=10000)
    ap.add_argument("--cf-items", type=int, default=10000, help="most popular products used for CF")
    ap.add_argument("--assoc-orders", type=int, default=200000, help="baskets sampled for FP-Growth")
    ap.add_argument("--assoc-items", type=int, default=2000)
    ap.add_argument("--min-support", type=float, default=0.001)
    ap.add_argument("--min-confidence", type=float, default=0.05)
    ap.add_argument("--min-lift", type=float, default=1.2)
    args = ap.parse_args()
    rng = np.random.default_rng(RANDOM_SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    t_all = time.time()

    con = duckdb.connect()
    con.execute(f"CREATE VIEW op AS SELECT * FROM '{P('order_products_clean')}'")
    pairs = con.execute("""SELECT user_id, product_id, COUNT(*)::INT AS n FROM op
                           WHERE split IN ('history','val') GROUP BY 1, 2""").df()
    truth_df = pd.read_parquet(P("truth_test"))
    last_basket = con.execute("SELECT user_id, product_id FROM op WHERE split = 'val'").df()
    names = pd.read_parquet(P("products"), columns=["product_id", "product_name"]).set_index("product_id")["product_name"]

    pop = pairs.groupby("product_id")["n"].sum().sort_values(ascending=False)
    items = pop.index[: args.cf_items].to_numpy()
    print(f"CF item set: top {len(items):,} products cover {pop.iloc[:args.cf_items].sum() / pop.sum():.1%} of purchases")

    users = np.sort(truth_df["user_id"].unique())
    X = build_matrix(pairs, users, items)
    row_of = {u: i for i, u in enumerate(users)}

    # ---- user groups (disjoint): tuning and evaluation
    perm = rng.permutation(users)
    n_tune = min(args.tune_users, len(users) // 3)
    n_eval = min(args.eval_users, len(users) - n_tune)
    tune_users, eval_users = perm[:n_tune], perm[n_tune:n_tune + n_eval]
    both = np.concatenate([tune_users, eval_users])
    print(f"users: {len(tune_users):,} tuning, {len(eval_users):,} evaluation")

    bought = pairs[pairs.user_id.isin(both)].groupby("user_id")["product_id"].agg(set).to_dict()
    truth = truth_df[truth_df.user_id.isin(both)].groupby("user_id")["product_id"].agg(set).to_dict()
    truth_new = {u: T - bought.get(u, set()) for u, T in truth.items()}
    share_new = np.mean([len(truth_new[u]) / len(truth[u]) for u in eval_users])
    print(f"share of evaluation-user test items that are new: {share_new:.1%}")

    # ---- Part A: new-item recommenders
    recs_all: dict[str, dict] = {}
    timings = {}

    top_pop = list(pop.index[:500])
    recs_all["popularity"] = {u: [p for p in top_pop if p not in bought.get(u, ())][:max(KS)] for u in both}

    models = [ItemCF(), SVDMF()]
    try:
        models.append(ALSMF())
    except ImportError:
        print("implicit not installed: skipping ALS")
    rows_both = np.array([row_of[u] for u in both])
    for m in models:
        t0 = time.time()
        m.fit(X)
        recs = {}
        for s in range(0, len(rows_both), 2000):
            rr = rows_both[s:s + 2000]
            Xu = X[rr]
            sc = m.scores(Xu, rr) if isinstance(m, ALSMF) else m.scores(Xu)
            top = top_new(sc, Xu, max(KS))
            for u_row, t in zip(rr, top):
                recs[users[u_row]] = list(items[t])
        recs_all[m.name] = recs
        timings[m.name] = time.time() - t0
        print(f"{m.name}: fitted and scored in {timings[m.name]:.0f}s")

    # ---- association rules (FP-Growth), mined on sampled history baskets
    hist_orders = con.execute("SELECT DISTINCT order_id FROM op WHERE split = 'history'").df()["order_id"].to_numpy()
    sample = rng.choice(hist_orders, size=min(args.assoc_orders, len(hist_orders)), replace=False)
    con.register("sample_orders", pd.DataFrame({"order_id": sample}))
    baskets = con.execute("SELECT o.order_id, o.product_id FROM op o JOIN sample_orders USING (order_id)").df()
    a_items = pop.index[: args.assoc_items].to_numpy()
    onehot = basket_frame(baskets, a_items)
    itemsets, rules, t_fp = mine(onehot, args.min_support, args.min_confidence, args.min_lift, "fpgrowth")
    print(f"FP-Growth: {len(onehot):,} baskets, {len(itemsets):,} frequent itemsets, {len(rules):,} rules in {t_fp:.1f}s")

    # Apriori vs FP-Growth on the same small dense sample (run-time comparison only;
    # Apriori is far more memory-hungry, so it is kept to 20,000 baskets x 200 products)
    small = onehot.iloc[: min(20000, len(onehot)), : min(200, onehot.shape[1])].sparse.to_dense().astype(bool)
    mining_rows = []
    for algo in ("fpgrowth", "apriori"):
        try:
            its, rl, t = mine(small, args.min_support, args.min_confidence, args.min_lift, algo)
            mining_rows.append({"algorithm": algo, "baskets": len(small), "items": small.shape[1],
                                "frequent_itemsets": len(its), "rules": len(rl), "seconds": round(t, 2)})
        except MemoryError:
            mining_rows.append({"algorithm": algo, "baskets": len(small), "items": small.shape[1], "seconds": "out of memory"})
    pd.DataFrame(mining_rows).to_csv(ROOT / "reports" / "association_mining.csv", index=False)

    rec_rules = RuleRecommender(rules)
    lb = last_basket[last_basket.user_id.isin(both)].groupby("user_id")["product_id"].agg(list).to_dict()
    recs_all["assoc_rules"] = {u: rec_rules.recommend(lb.get(u, []), bought.get(u, set()), max(KS))[0] for u in both}

    # ---- Part A results
    rows = []
    for name, recs in recs_all.items():
        row = {"method": name, **new_item_metrics(recs, truth_new, eval_users, len(pop))}
        row["tune_recall@10"] = new_item_metrics(recs, truth_new, tune_users, len(pop))["recall@10"]
        rows.append(row)
    res_a = pd.DataFrame(rows).set_index("method")
    res_a.to_csv(ROOT / "reports" / "recommenders_new_items.csv")
    best_new = res_a.drop(index="popularity", errors="ignore")["tune_recall@10"].idxmax()
    print(f"best new-item method on tuning users: {best_new}")

    # ---- Part B: hybrid shopping list
    pred = pd.read_parquet(P("predictions_test"), columns=["user_id", "product_id", "p_lgbm", "u_avg_basket"])
    pred = pred[pred.user_id.isin(both)].sort_values(["user_id", "p_lgbm"], ascending=[True, False])
    repl = pred.groupby("user_id")["product_id"].agg(list).to_dict()
    kk = pred.groupby("user_id")["u_avg_basket"].first().round().clip(lower=1).astype(int).to_dict()
    new_recs = recs_all[best_new]

    hyb_rows = []
    for f in (0.0, 0.1, 0.2, 0.3, 0.5):
        lists = {}
        for u in both:
            k = kk.get(u, 10)
            n_new = int(round(f * k))
            r_part = repl.get(u, [])[: k - n_new]
            n_part = [p for p in new_recs.get(u, []) if p not in r_part][: k - len(r_part)]
            lists[u] = r_part + n_part
        for grp, us in (("tuning", tune_users), ("evaluation", eval_users)):
            hyb_rows.append({"new_item_share_f": f, "users": grp, **list_metrics(lists, truth, truth_new, us)})
    hyb = pd.DataFrame(hyb_rows)
    best_f = hyb[hyb.users == "tuning"].set_index("new_item_share_f")["f1"].idxmax()
    hyb["chosen_on_tuning"] = hyb["new_item_share_f"] == best_f
    hyb.to_csv(ROOT / "reports" / "hybrid_test.csv", index=False)

    # ---- artefacts for the API / dashboard
    if isinstance(models[0], ItemCF):
        sp.save_npz(MODELS_DIR / "item_cf_similarity.npz", models[0].S)
        pd.DataFrame({"product_id": items}).to_parquet(MODELS_DIR / "item_index.parquet")
    if not rules.empty:
        out_rules = rules[["antecedents", "consequent", "support", "confidence", "lift"]].copy()
        out_rules["antecedents"] = out_rules["antecedents"].apply(lambda s: sorted(int(x) for x in s))
        out_rules.to_parquet(MODELS_DIR / "association_rules.parquet")
        top = out_rules.sort_values("lift", ascending=False).head(50).copy()
        top["if_bought"] = top["antecedents"].apply(lambda a: " + ".join(str(names.get(x, x)) for x in a))
        top["then_also"] = top["consequent"].map(names)
        top[["if_bought", "then_also", "support", "confidence", "lift"]].round(4) \
            .to_csv(ROOT / "reports" / "association_rules_top.csv", index=False)

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
    print("\n=== Part A: recommending NEW items (evaluation users) ===")
    print(res_a[[f"{m}@{k}" for k in KS for m in ("precision", "recall", "hit_rate")] + ["catalog_coverage@10"]].T.round(4))
    print("\n=== Association mining run time ===")
    print(pd.DataFrame(mining_rows).to_string(index=False))
    print(f"\n=== Part B: hybrid shopping list (new-item method: {best_new}; f chosen on tuning users = {best_f}) ===")
    print(hyb[hyb.users == "evaluation"].drop(columns="users").round(4).to_string(index=False))
    if not rules.empty:
        print("\nTop 5 rules by lift:")
        print(top[["if_bought", "then_also", "confidence", "lift"]].head(5).round(3).to_string(index=False))
    print(f"\nTotal time {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
