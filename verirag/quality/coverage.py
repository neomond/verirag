"""Taxonomy coverage measurement + budgeted subset selection (optimisation).

Objective: F(S) = sum_cells w_c * min(count_c(S), target)   -- monotone submodular
(a concave function of a modular count). Greedy selection therefore gives the
classic (1 - 1/e) approximation guarantee for budgeted max-coverage.
Tie-break: prefer tasks from under-represented templates (diversity).
"""
from __future__ import annotations

import math
import random
from collections import Counter

from ..synth.schema import Task


def coverage_report(tasks: list[Task], cells: list[tuple], target: int) -> dict:
    cnt = Counter(t.cell for t in tasks)
    filled = sum(min(cnt[c], target) for c in cells)
    hit = sum(cnt[c] > 0 for c in cells)
    full = sum(cnt[c] >= target for c in cells)
    probs = [cnt[c] / max(len(tasks), 1) for c in cells if cnt[c]]
    entropy = -sum(p * math.log(p) for p in probs) / math.log(len(cells))
    return {"n_tasks": len(tasks), "cells_total": len(cells), "cells_hit": hit, "cells_at_target": full,
            "weighted_coverage": round(filled / (target * len(cells)), 4),
            "normalised_entropy": round(entropy, 4),
            "empty_cells": [list(c) for c in cells if cnt[c] == 0]}


def greedy_select(tasks: list[Task], cells: list[tuple], target: int, budget: int,
                  weights: dict | None = None) -> list[Task]:
    weights = weights or {c: 1.0 for c in cells}
    chosen, cnt, tpl = [], Counter(), Counter()
    remaining = list(tasks)
    while remaining and len(chosen) < budget:
        def gain(t):
            g = weights.get(t.cell, 0.0) * (1.0 if cnt[t.cell] < target else 0.0)
            return (g, -tpl[t.template_id])
        best = max(remaining, key=gain)
        if gain(best)[0] == 0:  # all cells saturated: fill the rest by template diversity
            best = min(remaining, key=lambda t: (cnt[t.cell], tpl[t.template_id]))
        chosen.append(best)
        cnt[best.cell] += 1
        tpl[best.template_id] += 1
        remaining.remove(best)
    return chosen


def random_select(tasks: list[Task], budget: int, seed: int = 0) -> list[Task]:
    return random.Random(seed).sample(tasks, min(budget, len(tasks)))
