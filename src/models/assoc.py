"""Association rules (core capability 3): "frequently bought together".

FP-Growth (mlxtend) is run on a random sample of historical baskets, restricted to the most
popular products, to find frequent itemsets (up to 3 items) and rules A -> b with
support, confidence and lift. Apriori can be run on the same data for comparison.

Recommendation: for a customer, every rule whose antecedent is contained in their most
recent basket "fires"; each consequent b gets score = max confidence over the rules that
fire (ties broken by lift).
"""
from __future__ import annotations

import time
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth


def basket_frame(baskets: pd.DataFrame, items: np.ndarray) -> pd.DataFrame:
    """baskets: order_id, product_id. Returns a sparse boolean one-hot frame (orders x items)."""
    i_idx = {p: j for j, p in enumerate(items)}
    b = baskets[baskets["product_id"].isin(i_idx)]
    o_codes, o_uni = pd.factorize(b["order_id"])
    M = sp.csr_matrix((np.ones(len(b), dtype=bool), (o_codes, b["product_id"].map(i_idx).to_numpy())),
                      shape=(len(o_uni), len(items)))
    return pd.DataFrame.sparse.from_spmatrix(M, columns=[str(i) for i in items])  # mlxtend needs str names


def mine(onehot: pd.DataFrame, min_support: float, min_confidence: float, min_lift: float,
         algorithm: str = "fpgrowth", max_len: int = 3):
    t0 = time.time()
    if algorithm == "fpgrowth":
        itemsets = fpgrowth(onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    else:
        itemsets = apriori(onehot, min_support=min_support, use_colnames=True, max_len=max_len, low_memory=True)
    elapsed = time.time() - t0
    if itemsets.empty:
        return itemsets, pd.DataFrame(), elapsed
    try:
        rules = association_rules(itemsets, num_itemsets=len(onehot), metric="confidence",
                                  min_threshold=min_confidence)
    except TypeError:  # older mlxtend without num_itemsets
        rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[(rules["lift"] >= min_lift) & (rules["consequents"].apply(len) == 1)].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: frozenset(int(x) for x in s))
    rules["consequent"] = rules["consequents"].apply(lambda s: int(next(iter(s))))
    return itemsets, rules.reset_index(drop=True), elapsed


class RuleRecommender:
    name = "assoc_rules"

    def __init__(self, rules: pd.DataFrame):
        self.index = defaultdict(list)  # frozenset(antecedent) -> [(consequent, confidence, lift)]
        self.max_ant = 1
        for a, c, conf, lift in zip(rules["antecedents"], rules["consequent"], rules["confidence"], rules["lift"]):
            self.index[frozenset(a)].append((c, conf, lift))
            self.max_ant = max(self.max_ant, len(a))

    def recommend(self, basket, exclude, k: int):
        best = {}
        basket = sorted(set(basket))
        for size in range(1, self.max_ant + 1):
            for ant in combinations(basket, size):
                for c, conf, lift in self.index.get(frozenset(ant), ()):
                    if c in exclude:
                        continue
                    cur = best.get(c)
                    if cur is None or (conf, lift) > cur:
                        best[c] = (conf, lift)
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [c for c, _ in ranked], [s[0] for _, s in ranked]
