"""PyTorch dual-encoder dense retriever trained ONLY on synthetic query/doc pairs.

Architecture: BPE sub-word embeddings -> mean pool -> 2-layer MLP -> L2 norm.
Loss: InfoNCE with in-batch negatives (+ temperature), the standard
contrastive objective used for DPR/E5-style retrievers.
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..text.bpe import BPETokenizer


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean", padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids, offsets)
        return F.normalize(h + self.mlp(h), dim=-1)


class DenseRetriever:
    def __init__(self, tokenizer: BPETokenizer, dim: int = 128, seed: int = 0):
        torch.manual_seed(seed)
        self.tok = tokenizer
        self.q_enc = Encoder(len(tokenizer), dim)
        self.d_enc = Encoder(len(tokenizer), dim)
        self.temperature = 0.05
        self.doc_ids: list[str] = []
        self.doc_mat: torch.Tensor | None = None

    def _batch(self, texts):
        ids, offsets = [], []
        for t in texts:
            offsets.append(len(ids))
            ids.extend(self.tok.encode(t) or [1])
        return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)

    def fit(self, pairs: list[tuple[str, str]], epochs: int = 8, batch_size: int = 64, lr: float = 3e-3,
            seed: int = 0) -> list[float]:
        rng = random.Random(seed)
        params = list(self.q_enc.parameters()) + list(self.d_enc.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        history = []
        for _ in range(epochs):
            rng.shuffle(pairs)
            total, nb = 0.0, 0
            for i in range(0, len(pairs) - 1, batch_size):
                chunk = pairs[i:i + batch_size]
                # drop duplicate docs inside a batch so in-batch negatives are true negatives
                seen, uniq = set(), []
                for q, d in chunk:
                    if d not in seen:
                        seen.add(d)
                        uniq.append((q, d))
                if len(uniq) < 2:
                    continue
                q = self.q_enc(*self._batch([x for x, _ in uniq]))
                d = self.d_enc(*self._batch([y for _, y in uniq]))
                logits = q @ d.T / self.temperature
                loss = F.cross_entropy(logits, torch.arange(len(uniq)))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
                nb += 1
            history.append(round(total / max(nb, 1), 4))
        return history

    @torch.no_grad()
    def index(self, docs) -> "DenseRetriever":
        self.doc_ids = [d.id for d in docs]
        self.doc_mat = self.d_enc(*self._batch([f"{d.title}. {d.text}" for d in docs]))
        return self

    @torch.no_grad()
    def score_all(self, query: str) -> torch.Tensor:
        return (self.q_enc(*self._batch([query])) @ self.doc_mat.T).squeeze(0)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        s = self.score_all(query)
        vals, idx = torch.topk(s, min(k, len(self.doc_ids)))
        return [(self.doc_ids[i], float(v)) for v, i in zip(vals, idx)]
