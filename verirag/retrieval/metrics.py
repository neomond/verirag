"""Ranking metrics. `ranked` is a list of doc ids, `gold` a set of relevant ids."""
from __future__ import annotations

import math


def recall_at_k(ranked, gold, k):
    return len(set(ranked[:k]) & set(gold)) / max(len(gold), 1)


def mrr(ranked, gold):
    for i, d in enumerate(ranked, 1):
        if d in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, gold, k):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg else 0.0


def evaluate(run: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 10) -> dict:
    qs = [q for q in qrels if q in run]
    n = max(len(qs), 1)
    return {
        f"recall@{k}": round(sum(recall_at_k(run[q], qrels[q], k) for q in qs) / n, 4),
        "recall@1": round(sum(recall_at_k(run[q], qrels[q], 1) for q in qs) / n, 4),
        "mrr": round(sum(mrr(run[q], qrels[q]) for q in qs) / n, 4),
        f"ndcg@{k}": round(sum(ndcg_at_k(run[q], qrels[q], k) for q in qs) / n, 4),
        "n_queries": len(qs),
    }
