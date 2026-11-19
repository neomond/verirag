"""Automated graders + grader meta-evaluation.

A grader is only trustworthy if it is itself tested, so `meta_test_graders`
checks three properties on every task:
  * self-consistency  : the gold answer scores 1.0
  * robustness        : harmless format variants of gold ("15 AZN", "15.0", "Yes.") score 1.0
  * discrimination    : a plausible wrong answer scores 0.0
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..synth.schema import Task, UNANSWERABLE

ABSTAIN = ("unanswerable", "not in the", "cannot be determined", "no information", "i don't know", "not available",
           "unknown", "cannot answer")
_WORDNUM = {"zero": 0, "no": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@dataclass
class Grade:
    score: float
    passed: bool
    reason: str


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[^\w\s%-]", " ", s)
    s = re.sub(r"\b(plan|tariff|azn|gb|mbps|mah|hours?|months?|percent|%)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _first_number(s: str) -> float | None:
    m = re.search(r"-?\d+(?:[.,]\d+)?", s.replace(",", ""))
    if m:
        return float(m.group())
    for w in re.findall(r"[a-z]+", s.lower()):
        if w in _WORDNUM:
            return float(_WORDNUM[w])
    return None


def _is_abstain(pred: str) -> bool:
    p = pred.lower()
    return any(a in p for a in ABSTAIN)


def grade(task: Task, pred: str) -> Grade:
    pred = (pred or "").strip()
    if task.answer_type == "unanswerable":
        ok = _is_abstain(pred)
        return Grade(float(ok), ok, "abstained" if ok else "hallucinated_answer")
    if _is_abstain(pred):
        return Grade(0.0, False, "false_abstain")
    if task.answer_type == "number":
        gold, got = float(task.answer), _first_number(pred)
        if got is None:
            return Grade(0.0, False, "no_number")
        ok = abs(got - gold) <= task.tolerance
        return Grade(float(ok), ok, "numeric_match" if ok else f"numeric_mismatch({got}!={gold})")
    if task.answer_type == "bool":
        p = _norm(pred)
        val = "yes" if re.match(r"^(yes|true|correct|it does|y)\b", p) else "no" if re.match(r"^(no|false|not|n)\b", p) else None
        ok = val == task.answer
        return Grade(float(ok), ok, "bool_match" if ok else f"bool_mismatch({val})")
    if task.answer_type == "set":
        gold = {_norm(x) for x in task.answer.split(",")}
        got = {_norm(x) for x in re.split(r",| and ", pred) if x.strip()}
        tp = len(gold & got)
        f1 = 2 * tp / (len(gold) + len(got)) if gold or got else 1.0
        return Grade(f1, f1 == 1.0, f"set_f1={f1:.2f}")
    # string: normalised exact match, or gold fully contained as a token sequence
    g, p = _norm(task.answer), _norm(pred)
    ok = g == p or re.search(rf"\b{re.escape(g)}\b", p) is not None
    return Grade(float(ok), ok, "string_match" if ok else "string_mismatch")


def _variants(task: Task) -> tuple[list[str], str]:
    a = task.answer
    if task.answer_type == "number":
        unit = {"price": " AZN", "storage": " GB", "battery": " mAh", "speed": " Mbps", "coverage": "%"}
        u = next((v for k, v in unit.items() if k in task.template_id), "")
        wrong = str(int(float(a)) + max(3, int(task.tolerance) + 2))
        return [f"{a}{u}", f"{float(a):.1f}", f"The answer is {a}."], wrong
    if task.answer_type == "bool":
        return [a.capitalize() + ".", f"{a}, according to the docs"], "no" if a == "yes" else "yes"
    if task.answer_type == "unanswerable":
        return ["This information is not in the knowledge base.", "I don't know."], "42"
    return [a.upper(), f"The {a}", f"It is {a}."], "Something Else 123"


def meta_test_graders(tasks: list[Task]) -> dict:
    stats = {"self_consistency": [0, 0], "robustness": [0, 0], "discrimination": [0, 0]}
    failures = []
    for t in tasks:
        ok = grade(t, t.answer).passed
        stats["self_consistency"][0] += ok
        stats["self_consistency"][1] += 1
        variants, wrong = _variants(t)
        for v in variants:
            r = grade(t, v).passed
            stats["robustness"][0] += r
            stats["robustness"][1] += 1
            if not r:
                failures.append({"task": t.id, "variant": v, "kind": "robustness"})
        d = not grade(t, wrong).passed
        stats["discrimination"][0] += d
        stats["discrimination"][1] += 1
        if not d:
            failures.append({"task": t.id, "variant": wrong, "kind": "discrimination"})
    return {"rates": {k: round(a / max(b, 1), 4) for k, (a, b) in stats.items()},
            "n_checks": sum(b for _, b in stats.values()), "failures": failures[:20]}
