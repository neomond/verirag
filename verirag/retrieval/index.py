"""Inverted index + Okapi BM25, written from scratch.

Indexing: postings lists  term -> {doc_idx: tf}, doc lengths, document frequencies.
Querying: term-at-a-time score accumulation over postings (only touches docs
           that contain a query term -> sub-linear in corpus size).
Ranking:  BM25 with tunable k1 / b, top-k via a heap.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict

from ..text.preprocess import analyse


class InvertedIndex:
    def __init__(self, k1: float = 1.2, b: float = 0.75, field_boost: float = 2.0):
        self.k1, self.b, self.field_boost = k1, b, field_boost
        self.postings: dict[str, dict[int, float]] = defaultdict(dict)
        self.doc_len: list[float] = []
        self.doc_ids: list[str] = []

    def add(self, doc_id: str, text: str, title: str = "") -> None:
        idx = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        tf: Counter = Counter(analyse(text))
        for t in analyse(title):  # field weighting: title terms count more
            tf[t] += self.field_boost
        for term, f in tf.items():
            self.postings[term][idx] = f
        self.doc_len.append(sum(tf.values()))

    def build(self, docs) -> "InvertedIndex":
        for d in docs:
            self.add(d.id, d.text, d.title)
        self.N = len(self.doc_ids)
        self.avgdl = sum(self.doc_len) / max(self.N, 1)
        return self

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term, qtf in Counter(analyse(query)).items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for d, f in plist.items():
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[d] / self.avgdl)
                scores[d] += qtf * idf * f * (self.k1 + 1) / (f + norm)
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = self.score_all(query)
        top = heapq.nlargest(k, scores.items(), key=lambda x: x[1])
        return [(self.doc_ids[d], s) for d, s in top]

    def stats(self) -> dict:
        return {"docs": self.N, "terms": len(self.postings), "avg_doc_len": round(self.avgdl, 2),
                "postings": sum(len(p) for p in self.postings.values())}
