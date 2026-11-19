"""Contamination detection between an eval set and a training corpus.

Two complementary detectors (both from scratch):
  1. Exact n-gram overlap (GPT-3 / Llama style): flag an eval item if any of its
     word n-grams (n=8 by default, scaled down for short items) appears in training text.
  2. MinHash + LSH banding for *near*-duplicates (paraphrased leaks), with
     Jaccard estimated over word 3-shingles.
Plus a canary string that can be embedded in released eval files and searched
for in any future training dump.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from ..text.preprocess import tokenize

CANARY = "VERIRAG-CANARY-7f3c9e2a-do-not-train"
_P = (1 << 61) - 1


def ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def shingles(text: str, k: int = 3) -> set[int]:
    toks = tokenize(text)
    return {int(hashlib.md5(" ".join(toks[i:i + k]).encode()).hexdigest()[:15], 16)
            for i in range(max(len(toks) - k + 1, 1))}


class MinHasher:
    def __init__(self, num_perm: int = 128, bands: int = 32, seed: int = 1):
        assert num_perm % bands == 0
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _P, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _P, num_perm, dtype=np.uint64)
        self.num_perm, self.bands, self.rows = num_perm, bands, num_perm // bands

    def signature(self, sh: set[int]) -> np.ndarray:
        x = np.array(sorted(sh), dtype=np.uint64)[:, None]
        # (a*x + b) mod p with python ints to avoid uint64 overflow surprises
        hv = (x.astype(object) * self.a.astype(object) + self.b.astype(object)) % _P
        return np.array(hv.min(axis=0), dtype=np.uint64)

    @staticmethod
    def jaccard(s1: np.ndarray, s2: np.ndarray) -> float:
        return float((s1 == s2).mean())

    def lsh_buckets(self, sig: np.ndarray):
        for b in range(self.bands):
            yield b, hash(sig[b * self.rows:(b + 1) * self.rows].tobytes())


class ContaminationDetector:
    """Item-level detector. If answers are supplied, a match only counts when the
    training item also carries the same answer: a (question, answer) pair is what
    leaks, while sibling items from a shared template (different entity, different
    answer) are not flagged."""

    def __init__(self, train_texts: list[str], train_answers: list[str] | None = None, n: int = 8,
                 jaccard_threshold: float = 0.6, overlap_threshold: float = 0.5):
        self.n, self.thr, self.othr = n, jaccard_threshold, overlap_threshold
        self.mh = MinHasher()
        self.answers = [a.strip().lower() for a in train_answers] if train_answers else None
        self.ngram_index: dict[tuple, set[int]] = defaultdict(set)  # ngram -> train item ids
        for i, t in enumerate(train_texts):
            toks = tokenize(t)
            for k in {n, 6, 5}:
                for gram in ngrams(toks, k):
                    self.ngram_index[gram].add(i)
        self.sigs = [self.mh.signature(shingles(t)) for t in train_texts]
        self.buckets: dict[tuple, list[int]] = defaultdict(list)
        for i, s in enumerate(self.sigs):
            for key in self.mh.lsh_buckets(s):
                self.buckets[key].append(i)
        self.has_canary = any(CANARY in t for t in train_texts)

    def _ok(self, i: int, answer: str | None) -> bool:
        return self.answers is None or answer is None or self.answers[i] == answer.strip().lower()

    def check(self, text: str, answer: str | None = None) -> dict:
        toks = tokenize(text)
        n = self.n if len(toks) >= 14 else (6 if len(toks) >= 9 else 5)
        grams = ngrams(toks, n)
        hits: dict[int, int] = defaultdict(int)
        for gram in grams:
            for i in self.ngram_index.get(gram, ()):
                hits[i] += 1
        overlap = max((h / max(len(grams), 1) for i, h in hits.items() if self._ok(i, answer)), default=0.0)
        sig = self.mh.signature(shingles(text))
        cands = {i for key in self.mh.lsh_buckets(sig) for i in self.buckets.get(key, ())}
        best = max((self.mh.jaccard(sig, self.sigs[i]) for i in cands if self._ok(i, answer)), default=0.0)
        flagged = overlap >= self.othr or best >= self.thr
        return {"ngram_overlap": round(overlap, 3), "minhash_jaccard": round(best, 3), "n": n,
                "lsh_candidates": len(cands), "contaminated": flagged}

    def scan(self, items: list[tuple]) -> dict[str, dict]:
        return {it[0]: self.check(*it[1:]) for it in items}


def precision_recall(flags: dict[str, bool], truth: set[str]) -> dict:
    pred = {k for k, v in flags.items() if v}
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 1.0
    r = tp / len(truth) if truth else 1.0
    return {"precision": round(p, 4), "recall": round(r, 4), "flagged": len(pred), "planted": len(truth),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
