"""Groundedness check with no model and no network calls.

The assistant may answer only from tool observations. A bare number is allowed
on count/total questions. A name that merely contains digits, such as "Zen 99",
is refused.
"""
from __future__ import annotations

import re

from ..env.harness import ABSTAIN_ANSWER

AGG_CUES = ("how many", "count", "total", "average", "summed", "cheapest", "longest")

VERDICT_PLAIN = {
    "ok_grounded": "Allowed. The answer appears in the documents the assistant read.",
    "ok_bool": "Allowed. Yes/no answer.",
    "ok_derived": "Allowed. A computed number for a count or total.",
    "abstained": "Refused. The catalogue does not support an answer.",
    "blocked_ungrounded": "Blocked. That reply is not supported by the documents.",
}


def groundedness_guard(question: str, answer: str, observations: str) -> tuple[str, str]:
    """Returns (final_answer, verdict). Derived numbers are allowed for aggregation-style questions only."""
    a = answer.strip()
    if not a or "unanswerable" in a.lower() or a == ABSTAIN_ANSWER:
        return ABSTAIN_ANSWER, "abstained"
    if a.lower() in ("yes", "no") or a.lower().startswith(("yes", "no")):
        return a, "ok_bool"
    obs = observations.lower()
    nums = re.findall(r"\d+", a)
    if nums and all(n in obs for n in nums):
        return a, "ok_grounded"
    # a computed value (count/sum/avg) may legitimately not appear verbatim — but only a bare number,
    # never a name like "Zen 99" that merely contains digits
    if re.fullmatch(r"-?\d+(\.\d+)?", a) and any(c in question.lower() for c in AGG_CUES):
        return a, "ok_derived"
    if not nums and a.lower().strip(". ") in obs:
        return a, "ok_grounded"
    return ABSTAIN_ANSWER, "blocked_ungrounded"
