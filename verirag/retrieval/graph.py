"""Graph algorithms over the knowledge graph.

- PageRank (power iteration, implemented by hand) -> entity authority prior
- BFS shortest paths -> multi-hop question generation & path explanations
- Entity linking: map query strings to graph nodes
"""
from __future__ import annotations

import re
from collections import deque

import networkx as nx
import numpy as np


def pagerank(g: nx.DiGraph, damping: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> dict[str, float]:
    nodes = list(g.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    out_deg = np.array([g.out_degree(v) for v in nodes], dtype=float)
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = np.full(n, (1 - damping) / n)
        dangling = r[out_deg == 0].sum()
        new += damping * dangling / n
        for u, v in g.edges:
            new[idx[v]] += damping * r[idx[u]] / out_deg[idx[u]]
        if np.abs(new - r).sum() < tol:
            r = new
            break
        r = new
    return {v: float(r[idx[v]]) for v in nodes}


def bfs_path(g: nx.DiGraph, src: str, dst: str, max_hops: int = 4) -> list[str] | None:
    """Unweighted shortest path via BFS (returns node list)."""
    if src == dst:
        return [src]
    parent = {src: None}
    q = deque([(src, 0)])
    while q:
        u, depth = q.popleft()
        if depth >= max_hops:
            continue
        for v in g.successors(u):
            if v not in parent:
                parent[v] = u
                if v == dst:
                    path = [v]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    return path[::-1]
                q.append((v, depth + 1))
    return None


class EntityLinker:
    def __init__(self, g: nx.DiGraph):
        self.labels = sorted(((d["label"].lower(), n) for n, d in g.nodes(data=True)), key=lambda x: -len(x[0]))

    def link(self, text: str) -> list[str]:
        """Longest-match-first with word boundaries ("Nova 100" must not link to "Nova 10")."""
        t, found = text.lower(), []
        for label, node in self.labels:
            pat = rf"(?<![\w]){re.escape(label)}(?![\w])"
            if re.search(pat, t):
                found.append(node)
                t = re.sub(pat, " ", t)
        return found
