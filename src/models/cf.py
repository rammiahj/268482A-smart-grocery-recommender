"""Personalised recommendation (core capability 2): collaborative filtering.

Goal: suggest products a customer has NOT bought before (≈41% of a next order is new items),
learned from what similar customers buy.

Recommenders (all share .scores(user_rows) -> dense matrix over the item index):
  - ItemCF  item-based collaborative filtering: cosine similarity between products from
            co-purchases; keep each product's top-N neighbours; a user's score for item j is
            the sum of similarities between j and the items the user bought.
  - SVDMF   matrix factorisation by truncated SVD of the TF-IDF-weighted user x item matrix.
  - ALSMF   implicit-feedback ALS (the `implicit` library), if installed; otherwise skipped.

Items are restricted to the most popular N products (default 10,000) to keep similarity
matrices laptop-sized; the share of purchases they cover is printed.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.config import RANDOM_SEED


def build_matrix(pairs, user_ids, item_ids) -> sp.csr_matrix:
    """pairs: DataFrame user_id, product_id, n (purchase count). Returns users x items CSR (counts)."""
    u_idx = {u: i for i, u in enumerate(user_ids)}
    i_idx = {p: j for j, p in enumerate(item_ids)}
    keep = pairs["product_id"].isin(i_idx)
    rows = pairs.loc[keep, "user_id"].map(u_idx).to_numpy()
    cols = pairs.loc[keep, "product_id"].map(i_idx).to_numpy()
    vals = pairs.loc[keep, "n"].to_numpy(dtype=np.float32)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)), dtype=np.float32)


class ItemCF:
    name = "item_cf"

    def __init__(self, neighbours: int = 50, chunk: int = 1000):
        self.neighbours = neighbours
        self.chunk = chunk

    def fit(self, X: sp.csr_matrix):
        B = (X > 0).astype(np.float32).tocsc()
        n_items = B.shape[1]
        counts = np.asarray(B.sum(axis=0)).ravel()
        norm = np.sqrt(np.maximum(counts, 1.0))
        BT = B.T.tocsr()
        rows, cols, vals = [], [], []
        k = min(self.neighbours, n_items - 1)
        for start in range(0, n_items, self.chunk):
            stop = min(start + self.chunk, n_items)
            co = (BT @ B[:, start:stop]).toarray()             # items x chunk co-occurrence
            sim = co / norm[:, None] / norm[None, start:stop]  # cosine
            for c in range(stop - start):
                sim[start + c, c] = 0.0                         # no self-similarity
            top = np.argpartition(-sim, k, axis=0)[:k]          # top-k neighbours per column
            for c in range(stop - start):
                nb = top[:, c]
                s = sim[nb, c]
                ok = s > 0
                rows.append(nb[ok]); cols.append(np.full(ok.sum(), start + c)); vals.append(s[ok])
        self.S = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                                (np.concatenate(rows), np.concatenate(cols))), shape=(n_items, n_items))
        return self

    def scores(self, Xu: sp.csr_matrix) -> np.ndarray:
        return (((Xu > 0).astype(np.float32)) @ self.S).toarray()


class SVDMF:
    name = "svd_mf"

    def __init__(self, factors: int = 64):
        self.factors = factors

    def _weight(self, X):
        Xl = X.copy(); Xl.data = np.log1p(Xl.data)
        return normalize(Xl.multiply(self.idf).tocsr())

    def fit(self, X: sp.csr_matrix):
        df = np.asarray((X > 0).sum(axis=0)).ravel()
        self.idf = np.log(X.shape[0] / (1.0 + df)).astype(np.float32)
        self.svd = TruncatedSVD(n_components=self.factors, random_state=RANDOM_SEED)
        self.svd.fit(self._weight(X))
        return self

    def scores(self, Xu: sp.csr_matrix) -> np.ndarray:
        return self.svd.transform(self._weight(Xu)) @ self.svd.components_


class ALSMF:
    name = "als_mf"

    def __init__(self, factors: int = 64, iterations: int = 15):
        import implicit  # noqa: F401  (raises ImportError if unavailable)
        self.factors, self.iterations = factors, iterations

    def fit(self, X: sp.csr_matrix):
        from implicit.als import AlternatingLeastSquares
        from implicit.nearest_neighbours import bm25_weight
        self.model = AlternatingLeastSquares(factors=self.factors, iterations=self.iterations,
                                             regularization=0.05, random_state=RANDOM_SEED)
        self.model.fit(bm25_weight(X, K1=100, B=0.8).tocsr().astype(np.float32), show_progress=False)
        return self

    def scores(self, Xu: sp.csr_matrix, user_rows: np.ndarray | None = None) -> np.ndarray:
        uf = self.model.user_factors[user_rows]
        uf = uf.to_numpy() if hasattr(uf, "to_numpy") else np.asarray(uf)
        itf = self.model.item_factors
        itf = itf.to_numpy() if hasattr(itf, "to_numpy") else np.asarray(itf)
        return uf @ itf.T


def top_new(scores: np.ndarray, Xu: sp.csr_matrix, k: int) -> np.ndarray:
    """Top-k item columns per row, excluding items the user already bought."""
    s = scores.astype(np.float32, copy=True)
    r, c = Xu.nonzero()
    s[r, c] = -np.inf
    k = min(k, s.shape[1] - 1)
    top = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.take_along_axis(s, top, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(top, order, axis=1)
