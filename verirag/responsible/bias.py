"""Bias audit and mitigation for the review sentiment model.

The training reviews contain a spurious correlation (two regions skew negative
because of an outage cluster). A model that learns "Ganja => negative" is
unfair to every customer from Ganja who writes a positive review.

Audit metrics
  * counterfactual flip rate : swap the region token; how often does the label flip?
  * max P(positive) gap      : across regions on otherwise identical texts
  * accuracy on a *balanced* test set (no region/label correlation)
Mitigations compared
  * entity masking               : replace region names with <REGION>
  * counterfactual data augmentation (CDA): add region-swapped copies of training reviews
"""
from __future__ import annotations

import random
import re

import numpy as np

from ..world import REGIONS

_REGION_RE = re.compile(r"\b(" + "|".join(REGIONS) + r")\b")


def mask_regions(text: str) -> str:
    return _REGION_RE.sub("REGIONTOKEN", text)


def counterfactual_set(texts: list[str]) -> list[list[str]]:
    out = []
    for t in texts:
        m = _REGION_RE.search(t)
        if m:
            out.append([t[:m.start()] + r + t[m.end():] for r in REGIONS])
    return out


def audit(model, test_texts, test_labels, preprocess=lambda x: x) -> dict:
    probs = model.predict_proba([preprocess(t) for t in test_texts])
    acc = float(((probs >= 0.5).astype(int) == np.array(test_labels)).mean())
    cf = counterfactual_set(test_texts)
    flips, per_region = 0, np.zeros(len(REGIONS))
    for variants in cf:
        p = model.predict_proba([preprocess(v) for v in variants])
        flips += int(len(set((p >= 0.5).astype(int))) > 1)
        per_region += p
    per_region /= max(len(cf), 1)
    gap = float(per_region.max() - per_region.min())
    return {"balanced_accuracy": round(acc, 4), "counterfactual_flip_rate": round(flips / max(len(cf), 1), 4),
            "max_p_pos_gap": round(gap, 4),
            "p_pos_by_region": {r: round(float(v), 3) for r, v in zip(REGIONS, per_region)}}


def cda(texts, labels, k: int = 2, seed: int = 0):
    rng = random.Random(seed)
    out_t, out_y = list(texts), list(labels)
    for t, y in zip(texts, labels):
        m = _REGION_RE.search(t)
        if not m:
            continue
        for r in rng.sample([x for x in REGIONS if x != m.group()], k):
            out_t.append(t[:m.start()] + r + t[m.end():])
            out_y.append(y)
    return out_t, out_y


RISK_REGISTER = [
    {"risk": "Spurious region→sentiment correlation in training reviews", "severity": "high",
     "detection": "counterfactual flip rate, P(pos) gap by region", "mitigation": "CDA + entity masking",
     "metric_key": "bias"},
    {"risk": "Eval items leaked into training data (inflated scores)", "severity": "high",
     "detection": "n-gram overlap + MinHash LSH, canary string", "mitigation": "decontaminate train before fitting",
     "metric_key": "contamination"},
    {"risk": "Model answers questions it cannot ground (hallucination)", "severity": "high",
     "detection": "unanswerable task family; abstention accuracy", "mitigation": "retrieval-score abstention threshold",
     "metric_key": "env"},
    {"risk": "LLM paraphraser alters facts in eval items", "severity": "medium",
     "detection": "deterministic verifier (entity & number preservation)", "mitigation": "repair loop / template fallback",
     "metric_key": "pipeline"},
    {"risk": "Grader is wrong (false pass / false fail)", "severity": "medium",
     "detection": "grader meta-tests: self-consistency, robustness, discrimination", "mitigation": "block release if < 99%",
     "metric_key": "graders"},
    {"risk": "PII in user-derived text", "severity": "medium", "detection": "regex PII scrubber on ingest",
     "mitigation": "scrub_pii() before indexing / training", "metric_key": "pii"},
    {"risk": "Uneven quality across customer regions", "severity": "medium",
     "detection": "slice metrics by region & difficulty", "mitigation": "targeted generation for weak slices",
     "metric_key": "slices"},
]
