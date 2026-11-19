"""Hybrid retrieval + learning-to-rank (pointwise, scikit-learn).

Candidate generation: union of BM25 top-k and dense top-k.
Features per (query, doc): BM25, dense cosine, reciprocal ranks, PageRank of the
doc's entity, entity-link match, doc kind one-hot.
Model: GradientBoostingClassifier on relevance labels from synthetic training tasks.
Also provides Reciprocal Rank Fusion (RRF) as an unsupervised baseline.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

KINDS = ["plan", "device", "region", "outage", "distractor"]


class HybridRanker:
    def __init__(self, bm25, dense, docs, pr: dict[str, float], linker, k_cand: int = 30):
        self.bm25, self.dense, self.k = bm25, dense, k_cand
        self.docs = {d.id: d for d in docs}
        self.pr, self.linker = pr, linker
        self.model: GradientBoostingClassifier | None = None

    def candidates(self, q: str):
        b = self.bm25.search(q, self.k)
        d = self.dense.search(q, self.k)
        b_rank = {doc: i + 1 for i, (doc, _) in enumerate(b)}
        d_rank = {doc: i + 1 for i, (doc, _) in enumerate(d)}
        b_score, d_score = dict(b), dict(d)
        linked = set(self.linker.link(q))
        rows, ids = [], []
        for doc in set(b_rank) | set(d_rank):
            ent = self.docs[doc].entity
            kind = self.docs[doc].kind
            rows.append([
                b_score.get(doc, 0.0), d_score.get(doc, 0.0),
                1 / b_rank.get(doc, 100), 1 / d_rank.get(doc, 100),
                self.pr.get(ent, 0.0) * 100, float(ent in linked),
                *[float(kind == k) for k in KINDS],
            ])
            ids.append(doc)
        return ids, np.array(rows), b_rank, d_rank

    def fit(self, queries: list[str], gold: list[set[str]]) -> "HybridRanker":
        X, y = [], []
        for q, g in zip(queries, gold):
            ids, feats, *_ = self.candidates(q)
            X.append(feats)
            y.extend(int(i in g) for i in ids)
        self.model = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
        self.model.fit(np.vstack(X), np.array(y))
        return self

    def search(self, q: str, k: int = 10) -> list[tuple[str, float]]:
        ids, feats, *_ = self.candidates(q)
        s = self.model.predict_proba(feats)[:, 1]
        order = np.argsort(-s)[:k]
        return [(ids[i], float(s[i])) for i in order]

    def rrf(self, q: str, k: int = 10, c: int = 60) -> list[tuple[str, float]]:
        ids, _, b_rank, d_rank = self.candidates(q)
        s = {i: 1 / (c + b_rank.get(i, 1000)) + 1 / (c + d_rank.get(i, 1000)) for i in ids}
        return sorted(s.items(), key=lambda x: -x[1])[:k]

    def feature_importance(self) -> dict[str, float]:
        names = ["bm25", "dense", "bm25_rr", "dense_rr", "pagerank", "entity_link", *[f"kind_{k}" for k in KINDS]]
        return {n: round(float(v), 4) for n, v in zip(names, self.model.feature_importances_)}
