"""Shopping-list service: the logic behind the REST API (and the benchmark).

Combines the three core capabilities into one explainable result per customer:
  1. shopping_list        LightGBM replenishment: previously bought items most likely needed now
  2. you_might_also_like  item-based collaborative filtering: new items similar customers buy
  3. often_bought_with    association rules (FP-Growth) fired by the customer's latest basket

Design decision (from the hybrid evaluation): replenishment leads the list; new items are a
separate section, because mixing them in lowered list accuracy (F1 0.318 -> 0.304 at 10%).

Everything is loaded into memory once at start-up, so each request is a fast lookup.
Requires: src.models.train, src.models.score and src.models.run_recommenders to have run.
"""
from __future__ import annotations

import time
from itertools import combinations

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import MODELS_DIR, PROCESSED_DIR

P = lambda n: (PROCESSED_DIR / f"{n}.parquet").as_posix()  # noqa: E731
PRED_COLS = ["user_id", "product_id", "p_lgbm", "s_most_frequent", "u_orders", "u_avg_basket",
             "u_mean_order_gap", "u_reorder_ratio", "t_days_since_prior", "up_count",
             "up_mean_gap", "up_days_since_last", "up_due_ratio", "up_in_last_order"]
METHODS = ("lightgbm", "most_frequent")


def replenishment_reason(count, orders, gap, days, due, in_last) -> str:
    parts = []
    if np.isfinite(gap) and gap > 0:
        status = "Due now" if 0.8 <= due <= 1.5 else "Overdue" if due > 1.5 else "Not due yet"
        parts.append(f"{status}: usually every ~{gap:.0f} days, last bought {days:.0f} days ago")
    parts.append(f"bought in {int(count)} of {int(orders)} orders")
    if in_last:
        parts.append("in your last order")
    return "; ".join(parts)


class UnknownUser(KeyError):
    pass


class GroceryService:
    def __init__(self):
        self.load_seconds = None

    # ------------------------------------------------------------ loading
    @classmethod
    def load(cls) -> "GroceryService":
        t0 = time.time()
        s = cls()
        pred = pd.read_parquet(P("predictions_test"), columns=PRED_COLS)  # sorted by user, p_lgbm desc
        s.p_user = pred["user_id"].to_numpy(np.int32)
        s.p_cols = {c: pred[c].to_numpy(np.float32) for c in PRED_COLS[1:]}
        s.p_cols["product_id"] = pred["product_id"].to_numpy(np.int32)
        s.users, s.u_start = np.unique(s.p_user, return_index=True)
        s.u_end = np.append(s.u_start[1:], len(s.p_user))
        del pred

        prod = duckdb.sql(f"""
            SELECT p.product_id, p.product_name, d.department
            FROM '{P("products")}' p JOIN '{P("departments")}' d USING (department_id)""").df()
        s.name = dict(zip(prod.product_id, prod.product_name))
        s.dept = dict(zip(prod.product_id, prod.department))
        n_prod = int(prod.product_id.max()) + 1

        s.bought, s.last_basket = cls._user_matrices(s.users, n_prod)
        s.item_index = pd.read_parquet(MODELS_DIR / "item_index.parquet")["product_id"].to_numpy()
        s.S = sp.load_npz(MODELS_DIR / "item_cf_similarity.npz").tocsc()
        s.bought_cf = s.bought[:, s.item_index].tocsr()

        rules = pd.read_parquet(MODELS_DIR / "association_rules.parquet")
        s.rules = {}
        for a, c, conf, lift in zip(rules.antecedents, rules.consequent, rules.confidence, rules.lift):
            s.rules.setdefault(tuple(sorted(int(x) for x in a)), []).append((int(c), float(conf), float(lift)))
        s.max_ant = max((len(a) for a in s.rules), default=1)
        s.load_seconds = time.time() - t0
        return s

    @staticmethod
    def _user_matrices(users, n_prod):
        """users x products CSR of everything bought (history+val) and of the latest basket (val).
        Cached in models/ after the first build so later start-ups are fast."""
        path_b, path_l = MODELS_DIR / "user_bought.npz", MODELS_DIR / "user_last_basket.npz"
        if path_b.exists() and path_l.exists():
            B, L = sp.load_npz(path_b), sp.load_npz(path_l)
            if B.shape == (len(users), n_prod):
                return B.tocsr(), L.tocsr()
        con = duckdb.connect()
        df = con.execute(f"""SELECT user_id, product_id, split FROM '{P("order_products_clean")}'
                             WHERE split IN ('history','val')""").df()
        row = pd.Series(np.arange(len(users)), index=users)
        df = df[df.user_id.isin(row.index)]
        r = row.loc[df.user_id].to_numpy()
        B = sp.csr_matrix((np.ones(len(df), np.float32), (r, df.product_id.to_numpy())), shape=(len(users), n_prod))
        B.data[:] = 1.0
        v = (df.split == "val").to_numpy()
        L = sp.csr_matrix((np.ones(v.sum(), np.float32), (r[v], df.product_id.to_numpy()[v])), shape=(len(users), n_prod))
        sp.save_npz(path_b, B); sp.save_npz(path_l, L)
        return B, L

    # ------------------------------------------------------------ helpers
    def _row(self, user_id: int) -> int:
        i = np.searchsorted(self.users, user_id)
        if i >= len(self.users) or self.users[i] != user_id:
            raise UnknownUser(user_id)
        return int(i)

    def _item(self, pid, **extra) -> dict:
        return {"product_id": int(pid), "product_name": self.name.get(int(pid), str(pid)),
                "department": self.dept.get(int(pid), ""), **extra}

    def default_k(self, user_id: int) -> int:
        i = self._row(user_id)
        return max(1, int(round(float(self.p_cols["u_avg_basket"][self.u_start[i]]))))

    def profile(self, user_id: int) -> dict:
        j = self.u_start[self._row(user_id)]
        c = self.p_cols
        return {"user_id": int(user_id), "orders": int(c["u_orders"][j]), "avg_basket": float(c["u_avg_basket"][j]),
                "avg_days_between_orders": float(c["u_mean_order_gap"][j]),
                "habit_ratio": float(c["u_reorder_ratio"][j]), "next_trip_in_days": float(c["t_days_since_prior"][j]),
                "candidates": int(self.u_end[self._row(user_id)] - j)}

    # ------------------------------------------------------------ capability 1: replenishment
    def shopping_list(self, user_id: int, k: int | None = None, method: str = "lightgbm") -> list[dict]:
        """method: 'lightgbm' (the model) or 'most_frequent' (the rule-based baseline, for comparison)."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        i = self._row(user_id)
        k = k or self.default_k(user_id)
        a, e = int(self.u_start[i]), int(self.u_end[i])
        c = self.p_cols
        if method == "lightgbm":
            rows, score_col = range(a, min(a + k, e)), "p_lgbm"          # already sorted by p_lgbm
        else:
            rows, score_col = a + np.argsort(-c["s_most_frequent"][a:e], kind="stable")[:k], "up_count"
        return [self._item(c["product_id"][j], score=round(float(c[score_col][j]), 4),
                           reason=replenishment_reason(c["up_count"][j], c["u_orders"][j], c["up_mean_gap"][j],
                                                       c["up_days_since_last"][j], c["up_due_ratio"][j],
                                                       c["up_in_last_order"][j]))
                for j in rows]

    # ------------------------------------------------------------ capability 2: collaborative filtering
    def recommendations(self, user_id: int, k: int = 10, exclude=()) -> list[dict]:
        i = self._row(user_id)
        xu = self.bought_cf[i]
        scores = (xu @ self.S).toarray().ravel()
        scores[xu.indices] = -np.inf                                  # never suggest what they already buy
        for pid in exclude:
            scores[self.item_index == pid] = -np.inf
        top = np.argsort(-scores)[:k]
        out = []
        for j in top:
            if not np.isfinite(scores[j]) or scores[j] <= 0:
                break
            sims = self.S[xu.indices, j].toarray().ravel()            # which bought item explains it
            because = self.item_index[xu.indices[int(np.argmax(sims))]]
            out.append(self._item(self.item_index[j], score=round(float(scores[j]), 4),
                                  reason=f"Customers who buy {self.name.get(int(because), because)} also buy this"))
        return out

    # ------------------------------------------------------------ capability 3: association rules
    def _fire(self, basket, exclude, k):
        best = {}
        basket = sorted(set(int(x) for x in basket))
        for size in range(1, self.max_ant + 1):
            for ant in combinations(basket, size):
                for c, conf, lift in self.rules.get(ant, ()):
                    if c in exclude:
                        continue
                    if c not in best or (conf, lift) > best[c][:2]:
                        best[c] = (conf, lift, ant)
        ranked = sorted(best.items(), key=lambda kv: kv[1][:2], reverse=True)[:k]
        return [self._item(c, confidence=round(conf, 4), lift=round(lift, 2),
                           reason="Often bought with " + " + ".join(self.name.get(a, str(a)) for a in ant))
                for c, (conf, lift, ant) in ranked]

    def bought_together_for_user(self, user_id: int, k: int = 10, exclude=()) -> list[dict]:
        i = self._row(user_id)
        basket = self.last_basket[i].indices
        # never suggest something that is already in the basket the rules were fired from
        return self._fire(basket, set(exclude) | {int(x) for x in basket}, k)

    def bought_together_for_product(self, product_id: int, k: int = 10) -> list[dict]:
        return self._fire([product_id], set(), k)

    # ------------------------------------------------------------ the combined shopping list
    def full_list(self, user_id: int, k: int | None = None, extras: int = 5, method: str = "lightgbm") -> dict:
        main = self.shopping_list(user_id, k, method)
        shown = {x["product_id"] for x in main}
        new = self.recommendations(user_id, extras, exclude=shown)
        shown |= {x["product_id"] for x in new}                     # no product appears twice
        return {
            "user_id": int(user_id),
            "shopping_list": main,
            "you_might_also_like": new,
            "often_bought_with": self.bought_together_for_user(user_id, extras, exclude=shown),
        }
