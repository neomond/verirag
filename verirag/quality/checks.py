"""Quality-control suite run by the Critic agent on every candidate task."""
from __future__ import annotations

import re

from ..synth.schema import Task, UNANSWERABLE
from ..world import REGIONS
from ..retrieval.graph import EntityLinker
from .contamination import MinHasher, shingles


class QualityChecker:
    def __init__(self, docs, linker: EntityLinker, near_dup_threshold: float = 0.85):
        self.doc_text = {d.id: d.text for d in docs}
        self.linker = linker
        self.region_names = REGIONS
        self.mh = MinHasher(num_perm=64, bands=16)
        self.thr = near_dup_threshold
        self._sig_cache: dict[str, object] = {}

    def check(self, t: Task) -> list[str]:
        issues = []
        # 1. evidence grounding: every span must literally exist in its doc
        for ev in t.evidence:
            if ev.doc_id not in self.doc_text:
                issues.append(f"missing_doc:{ev.doc_id}")
            elif ev.span not in self.doc_text[ev.doc_id]:
                issues.append(f"span_not_found:{ev.doc_id}")
        # 2. gold docs must be covered by evidence (no unexplained gold)
        if t.answer_type != "unanswerable" and set(t.gold_docs) - {e.doc_id for e in t.evidence}:
            issues.append("gold_without_evidence")
        # 3. answer leakage (comparison answers are options by design)
        if t.skill not in ("comparison",) and t.answer_type in ("string", "number") and t.answer != UNANSWERABLE:
            if t.answer_type == "string" and t.answer.lower() in t.question.lower():
                issues.append("answer_leak")
        # 4. entity ambiguity: answerable lookups must mention exactly one linkable entity
        if t.skill in ("lookup", "boolean") and t.domain != "outage":
            ents = [e for e in self.linker.link(t.question) if not e.startswith("region:") or t.domain == "region"]
            if t.domain != "region" and len(ents) != 1:
                issues.append(f"ambiguous_entity:{len(ents)}")
        # 5. unanswerable must not accidentally name a real entity + real attribute word in the corpus
        if t.answer_type == "unanswerable" and t.difficulty == "hard" and self.linker.link(t.question):
            linked = [e for e in self.linker.link(t.question) if not e.startswith("region:")]
            if linked:
                issues.append("unanswerable_links_real_entity")
        # 6. self-relation: the same entity mentioned twice in a relational question ("does X border X?")
        if t.skill in ("boolean", "comparison"):
            names = re.findall(r"\b(" + "|".join(self.region_names) + r")\b", t.question)
            if len(names) != len(set(names)):
                issues.append("self_relation")
        # 7. surface sanity
        if not t.question.rstrip().endswith(("?", ".")):
            issues.append("bad_punctuation")
        return issues

    def _sig(self, t: Task):
        if t.id not in self._sig_cache:
            self._sig_cache[t.id] = self.mh.signature(shingles(t.question))
        return self._sig_cache[t.id]

    def is_near_duplicate(self, t: Task, pool) -> bool:
        s = self._sig(t)
        return any(o.answer == t.answer and self.mh.jaccard(s, self._sig(o)) >= self.thr for o in pool)
