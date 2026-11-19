"""Byte-Pair-Encoding tokenizer trained from scratch.

Used as the sub-word vocabulary for the PyTorch dense retriever, so the
model can handle unseen plan / device names by composing sub-words.
"""
from __future__ import annotations

from collections import Counter

from .preprocess import tokenize

EOW = "</w>"


class BPETokenizer:
    def __init__(self, num_merges: int = 400):
        self.num_merges = num_merges
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}

    @staticmethod
    def _pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
        return {(word[i], word[i + 1]) for i in range(len(word) - 1)}

    def fit(self, texts: list[str]) -> "BPETokenizer":
        words = Counter(tuple(w) + (EOW,) for t in texts for w in tokenize(t))
        for _ in range(self.num_merges):
            stats: Counter = Counter()
            for w, f in words.items():
                for i in range(len(w) - 1):
                    stats[(w[i], w[i + 1])] += f
            if not stats:
                break
            best = max(stats, key=stats.get)
            if stats[best] < 2:
                break
            self.merges.append(best)
            words = Counter({self._merge(w, best): f for w, f in words.items()})
        symbols = {s for w in words for s in w} | {c for t in texts for c in "".join(tokenize(t))} | {EOW}
        for a, b in self.merges:
            symbols.add(a + b)
        self.vocab = {"<pad>": 0, "<unk>": 1, **{s: i + 2 for i, s in enumerate(sorted(symbols))}}
        self._rank = {m: i for i, m in enumerate(self.merges)}
        self._cache: dict[str, list[str]] = {}
        return self

    @staticmethod
    def _merge(word, pair):
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    def encode_word(self, w: str) -> list[str]:
        if w in self._cache:
            return self._cache[w]
        word = tuple(w) + (EOW,)
        while len(word) > 1:
            cands = [(self._rank.get(p, 1e9), p) for p in self._pairs(word)]
            rank, pair = min(cands)
            if rank == 1e9:
                break
            word = self._merge(word, pair)
        self._cache[w] = list(word)
        return list(word)

    def encode(self, text: str) -> list[int]:
        return [self.vocab.get(s, 1) for w in tokenize(text) for s in self.encode_word(w)]

    def __len__(self):
        return len(self.vocab)
