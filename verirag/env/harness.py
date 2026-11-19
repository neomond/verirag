"""Verifiable evaluation environment (gym-style) + reference systems under test.

    env = VerifiableEnv(tasks)
    obs = env.reset()                     # {"task_id", "question"}
    obs, reward, done, info = env.step(answer, retrieved_doc_ids)

Reward is computed by the automated grader (answer correctness) and a
retrieval grader (gold-evidence recall), so any agent — rule-based, RAG, or an
LLM tool-user — can be scored reproducibly, and RL-style training loops can be
plugged in directly.
"""
from __future__ import annotations

import re
from collections import defaultdict

from ..quality.graders import grade
from ..synth.schema import Task

ABSTAIN_ANSWER = "This is not in the knowledge base (UNANSWERABLE)."


class VerifiableEnv:
    def __init__(self, tasks: list[Task], answer_weight: float = 0.8):
        self.tasks, self.w = tasks, answer_weight
        self.i = -1
        self.log: list[dict] = []

    def reset(self):
        self.i = 0
        self.log = []
        return self._obs()

    def _obs(self):
        t = self.tasks[self.i]
        return {"task_id": t.id, "question": t.question}

    def step(self, answer: str, retrieved: list[str] | None = None):
        t = self.tasks[self.i]
        g = grade(t, answer)
        retrieved = retrieved or []
        r_rec = (len(set(retrieved) & set(t.gold_docs)) / len(t.gold_docs)) if t.gold_docs else float(g.passed)
        reward = self.w * g.score + (1 - self.w) * r_rec
        info = {"task_id": t.id, "skill": t.skill, "domain": t.domain, "difficulty": t.difficulty,
                "answer_score": g.score, "retrieval_recall": round(r_rec, 3), "reason": g.reason,
                "pred": answer, "gold": t.answer}
        self.log.append(info)
        self.i += 1
        done = self.i >= len(self.tasks)
        return (None if done else self._obs()), reward, done, info

    def run(self, agent) -> dict:
        obs, done = self.reset(), False
        while not done:
            ans, docs = agent.act(obs["question"])
            obs, _, done, _ = self.step(ans, docs)
        return self.summary()

    def summary(self) -> dict:
        def agg(rows):
            return {"n": len(rows), "accuracy": round(sum(r["answer_score"] for r in rows) / max(len(rows), 1), 4),
                    "retrieval_recall": round(sum(r["retrieval_recall"] for r in rows) / max(len(rows), 1), 4)}
        by = defaultdict(lambda: defaultdict(list))
        for r in self.log:
            for key in ("skill", "domain", "difficulty"):
                by[key][r[key]].append(r)
        errors = defaultdict(int)
        for r in self.log:
            if r["answer_score"] < 1:
                errors[r["reason"].split("(")[0]] += 1
        return {"overall": agg(self.log), **{k: {v: agg(rows) for v, rows in d.items()} for k, d in by.items()},
                "error_types": dict(errors)}


# ---------------------------------------------------------------- reference agent: retrieve + extractive reader
_PATTERNS = [  # (question keywords, regex over doc text)
    (("battery", "mah"), r"(\d+) mAh"),
    (("storage", "gigabytes of space", "room for photos"), r"(\d+) GB storage"),
    (("coverage", "share of people", "population can get 5g"), r"reaches (\d+)%"),
    (("download", "mbps", "fast"), r"(\d+) Mbps"),
    (("hours", "how long", "duration", "without service"), r"for (\d+) hours"),
    (("cause", "why", "behind"), r"due to ([a-z ]+)\."),
    (("data", "gigabytes", "internet allowance", "gb"), r"includes (unlimited|\d+) (?:data|GB)"),
    (("minutes", "talk", "calling"), r"(\d+) minutes"),
    (("contract", "locked in", "commit"), r"(no contract|\d+)-?(?:month)?"),
    (("year", "launch", "since when", "introduce"), r"launched in (\d{4})"),
    (("price", "cost", "pay", "bill", "azn", "set me back", "amount"), r"(\d+) AZN"),
]


class RAGAgent:
    """Retriever + rule-based extractive reader with an abstention threshold."""

    def __init__(self, retriever, docs, linker, k: int = 5, abstain_below: float | None = None):
        self.r, self.docs, self.linker, self.k = retriever, {d.id: d for d in docs}, linker, k
        self.abstain_below = abstain_below

    def act(self, question: str):
        hits = self.r.search(question, self.k)
        ids = [d for d, _ in hits]
        linked = [e for e in self.linker.link(question) if not e.startswith("region:")] or self.linker.link(question)
        if self.abstain_below is not None and (not hits or hits[0][1] < self.abstain_below):
            return ABSTAIN_ANSWER, ids
        if not linked and not re.search(r"incident \d+", question.lower()):
            return ABSTAIN_ANSWER, ids
        # prefer a retrieved doc whose entity is linked in the question
        cand = [d for d in ids if self.docs[d].entity in linked] or ids
        if m := re.search(r"incident (\d+)", question.lower()):
            cand = [d for d in ids if d.endswith(f"outage:{m.group(1)}")] or []
            if not cand:
                return ABSTAIN_ANSWER, ids
        if not cand:
            return ABSTAIN_ANSWER, ids
        text, q = self.docs[cand[0]].text, question.lower()
        if re.match(r"^(does|is|can|do)\b", q.split(": ")[-1].replace("hi, ", "")):
            neg = re.search(r"not (included|available|support)", text)
            return ("no" if neg else "yes"), ids
        for keys, pat in _PATTERNS:
            if any(k in q for k in keys):
                if m := re.search(pat, text):
                    return m.group(1), ids
        return ABSTAIN_ANSWER, ids


class OracleRetriever:
    """Returns gold docs first — isolates reader errors from retrieval errors."""

    def __init__(self, tasks: list[Task]):
        self.gold = {t.question: t.gold_docs for t in tasks}

    def search(self, q, k=5):
        return [(d, 1.0) for d in self.gold.get(q, [])[:k]]
