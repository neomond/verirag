"""Sentiment classifiers on customer reviews.

* `SklearnSentiment`: TF-IDF (word 1-2 grams) + LogisticRegression.
* `TorchSentiment`  : fastText-style model in PyTorch (EmbeddingBag over word +
                       bigram hashes) — tiny, fast, and easy to explain.
Both expose `predict_proba(texts) -> np.ndarray` so the bias audit is model-agnostic.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..text.preprocess import tokenize


class SklearnSentiment:
    def __init__(self):
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), min_df=2,
                                   sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000, C=4.0)

    def fit(self, texts, labels):
        self.clf.fit(self.vec.fit_transform(texts), labels)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform(texts))[:, 1]

    def top_features(self, k=8) -> dict:
        names = np.array(self.vec.get_feature_names_out())
        coef = self.clf.coef_[0]
        return {"positive": names[np.argsort(-coef)[:k]].tolist(), "negative": names[np.argsort(coef)[:k]].tolist()}


class _FastText(nn.Module):
    def __init__(self, buckets, dim=32):
        super().__init__()
        self.emb = nn.EmbeddingBag(buckets, dim, mode="mean")
        self.out = nn.Linear(dim, 1)

    def forward(self, ids, offsets):
        return self.out(self.emb(ids, offsets)).squeeze(-1)


class TorchSentiment:
    def __init__(self, buckets: int = 2 ** 15, dim: int = 32, seed: int = 0):
        torch.manual_seed(seed)
        self.buckets = buckets
        self.model = _FastText(buckets, dim)

    def _feats(self, text):
        toks = tokenize(text)
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        return [hash(g) % self.buckets for g in grams] or [0]

    def _batch(self, texts):
        ids, offs = [], []
        for t in texts:
            offs.append(len(ids))
            ids.extend(self._feats(t))
        return torch.tensor(ids), torch.tensor(offs)

    def fit(self, texts, labels, epochs: int = 6, lr: float = 0.05, bs: int = 64):
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        y = torch.tensor(labels, dtype=torch.float32)
        g = torch.Generator().manual_seed(0)
        for _ in range(epochs):
            perm = torch.randperm(len(texts), generator=g)
            for i in range(0, len(texts), bs):
                idx = perm[i:i + bs]
                logits = self.model(*self._batch([texts[j] for j in idx]))
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict_proba(self, texts) -> np.ndarray:
        return torch.sigmoid(self.model(*self._batch(texts))).numpy()


def accuracy(model, texts, labels) -> float:
    return float(((model.predict_proba(texts) >= 0.5).astype(int) == np.array(labels)).mean())
