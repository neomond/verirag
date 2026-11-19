"""Agent orchestration for synthetic eval-task production.

    Planner ──► Generator ──► Paraphraser (LLM) ──► Verifier ──► Critic ──► accept
                    ▲                                   │ fail        │ fail
                    └────────── Repair loop (≤ max_retries) ◄─────────┘

* Planner reads the coverage gaps and allocates the generation budget per taxonomy cell.
* Generator is programmatic (truth comes from the world, never from the LLM).
* Paraphraser is an LLM call governed by a versioned prompt in prompts/.
* Verifier is deterministic: entity + number preservation, answer-leak check.
* Critic runs the QC suite. Failures are routed back for repair or dropped.

Every step is logged into a trajectory so rejected items can be audited.
The `LLM` interface has an offline rule-based backend (default, reproducible,
no API key) and an optional Anthropic backend (set ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .schema import Task, UNANSWERABLE
from .generators import TaskFactory


# ----------------------------------------------------------------------------- LLM backends
class LLM:
    name = "base"

    def complete(self, prompt: str, **kw) -> str:
        raise NotImplementedError


class RuleBasedLLM(LLM):
    """Deterministic stand-in so the whole pipeline runs offline and in CI."""
    name = "rule-based-v1"
    SWAPS = [("What is", "Could you tell me"), ("How many", "What number of"), ("Which", "Which one"),
             ("monthly", "per-month"), ("plan", "tariff"), ("phone", "handset"), ("phones", "handsets")]
    PREFIX = ["", "Quick question: ", "Hi, ", "Please help: ", "I'd like to know: "]

    def __init__(self, seed: int = 0, error_rate: float = 0.08):
        self.rng = random.Random(seed)
        self.error_rate = error_rate  # simulates LLM mistakes so the verifier has work to do
        self.injected = 0  # ground truth for measuring verifier recall

    def complete(self, prompt: str, **kw) -> str:
        q = prompt.split("Question:")[-1].split("Rewritten:")[0].strip()
        out = q
        self.last_injected = False
        for a, b in self.rng.sample(self.SWAPS, 2):
            if a in out:
                out = out.replace(a, b, 1)
        if self.rng.random() < self.error_rate:  # corrupt a number or drop an entity token
            self.injected += 1
            self.last_injected = True
            nums = re.findall(r"\d+", out)
            out = out.replace(nums[0], str(int(nums[0]) + 1), 1) if nums else out.replace(out.split()[-1], "it?")
        prefix = self.rng.choice(self.PREFIX)
        return prefix + (out[0].lower() + out[1:] if prefix else out)


class AnthropicLLM(LLM):
    def __init__(self, model: str = "claude-haiku-5-5"):
        import anthropic  # optional dependency
        self.client = anthropic.Anthropic()
        self.model, self.name = model, f"anthropic:{model}"

    def complete(self, prompt: str, max_tokens: int = 120, **kw) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=0.7,
                                          messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip().splitlines()[0]


def get_llm(seed: int = 0) -> LLM:
    if os.getenv("ANTHROPIC_API_KEY") and os.getenv("VERIRAG_USE_LLM") == "1":
        return AnthropicLLM()
    return RuleBasedLLM(seed=seed)


def load_prompt(name: str, root: str = "prompts") -> tuple[str, str]:
    path = sorted(Path(root).glob(f"{name}_v*.md"))[-1]
    return path.read_text(), path.stem.split("_")[-1]


# ----------------------------------------------------------------------------- verifier
PROTECTED_TERMS = ["launch", "average", "longest", "total", "cheap", "least", "most", "biggest", "largest", "fastest",
                   "highest", "widest", "cause", "disruption", "outage", "incident", "battery", "storage", "price",
                   "cost", "data", "minutes", "contract", "coverage", "download", "roaming", "5g", "neighbour",
                   "border", "bundle", "upgrade", "at least", "more than", "above", "exceed"]


def verify_paraphrase(original: str, rewritten: str, answer: str, entity_names: list[str]) -> list[str]:
    issues = []
    for name in entity_names:
        if name in original and name not in rewritten:
            issues.append(f"entity_dropped:{name}")
    if Counter(re.findall(r"\d+", original)) != Counter(re.findall(r"\d+", rewritten)):
        issues.append("numbers_changed")
    if answer not in ("yes", "no", UNANSWERABLE) and len(answer) > 2 and answer.lower() in rewritten.lower() \
            and answer.lower() not in original.lower():
        issues.append("answer_leak")
    from ..text.preprocess import analyse  # content-word preservation (catches dropped attribute words)
    orig_c, new_c = set(analyse(original)), set(analyse(rewritten))
    if orig_c and len(orig_c & new_c) / len(orig_c) < 0.75:
        issues.append("content_drift")
    # meaning-critical domain terms must survive verbatim (conservative: trades some recall of good
    # paraphrases for precision — a wrong eval item is far costlier than a discarded rewrite)
    for term in PROTECTED_TERMS:
        if re.search(rf"\b{term}", original.lower()) and not re.search(rf"\b{term}", rewritten.lower()):
            issues.append(f"protected_term_dropped:{term}")
    if re.search(r"\b(it|this|that)\?$", rewritten.strip().lower()) and not \
            re.search(r"\b(it|this|that)\?$", original.strip().lower()):
        issues.append("dangling_pronoun")
    if not 10 <= len(rewritten) <= 300:
        issues.append("length")
    return issues


# ----------------------------------------------------------------------------- orchestration
@dataclass
class Trajectory:
    cell: tuple
    steps: list[dict] = field(default_factory=list)
    accepted: bool = False


class Orchestrator:
    def __init__(self, factory: TaskFactory, llm: LLM, qc, entity_names: list[str],
                 paraphrase_rate: float = 0.5, max_retries: int = 2, seed: int = 0):
        self.f, self.llm, self.qc = factory, llm, qc
        self.entity_names = sorted(entity_names, key=len, reverse=True)
        self.paraphrase_rate, self.max_retries = paraphrase_rate, max_retries
        self.rng = random.Random(seed)
        self.prompt, self.prompt_version = load_prompt("paraphrase")
        self.trajectories: list[Trajectory] = []
        self.counters = Counter()

    def plan(self, cells, have: Counter, target: int, overgen: float) -> dict:
        """Planner: budget per cell = gap to target x over-generation factor."""
        return {c: max(0, int(round((target - have[c]) * overgen))) for c in cells}

    def produce_one(self, cell) -> Task | None:
        traj = Trajectory(cell=cell)
        self.trajectories.append(traj)
        task = self.f.generate(*cell)
        self.counters["generated"] += 1
        if task is None:
            traj.steps.append({"step": "generate", "status": "no_valid_instance"})
            self.counters["gen_none"] += 1
            return None
        traj.steps.append({"step": "generate", "id": task.id, "template": task.template_id})
        if self.rng.random() < self.paraphrase_rate:
            for attempt in range(self.max_retries + 1):
                out = self.llm.complete(self.prompt.format(question=task.question))
                issues = verify_paraphrase(task.question, out, task.answer, self.entity_names)
                traj.steps.append({"step": "paraphrase", "attempt": attempt, "out": out, "issues": issues})
                self.counters["llm_calls"] += 1
                inj = getattr(self.llm, "last_injected", None)
                if inj is not None:  # confusion matrix of the verifier vs. ground-truth corruptions
                    self.counters[f"verifier_{'tp' if inj and issues else 'fn' if inj else 'fp' if issues else 'tn'}"] += 1
                if not issues:
                    task = task.model_copy(update={"question": out, "generator": f"fact_template+{self.llm.name}",
                                                   "prompt_version": self.prompt_version})
                    break
                self.counters["verifier_reject"] += 1
                if attempt == self.max_retries:
                    traj.steps.append({"step": "repair", "action": "fallback_to_template_wording"})
                    self.counters["repair_fallback"] += 1
        problems = self.qc.check(task)
        traj.steps.append({"step": "critic", "issues": problems})
        if problems:
            self.counters["qc_reject"] += 1
            for p in problems:
                self.counters[f"qc:{p.split(':')[0]}"] += 1
            return None
        traj.accepted = True
        self.counters["accepted"] += 1
        return task

    def run(self, cells, target: int, overgen: float = 2.0, max_rounds: int = 4) -> list[Task]:
        pool: dict[str, Task] = {}
        have: Counter = Counter()
        for _ in range(max_rounds):
            budget = self.plan(cells, have, target, overgen)
            if not any(budget.values()):
                break
            for cell, n in budget.items():
                for _ in range(n):
                    t = self.produce_one(cell)
                    if t is None:
                        continue
                    if t.id in pool or self.qc.is_near_duplicate(t, pool.values()):
                        self.counters["dedup_reject"] += 1
                        continue
                    pool[t.id] = t
                    have[t.cell] += 1
        return list(pool.values())
