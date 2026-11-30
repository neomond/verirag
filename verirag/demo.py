"""Offline buyer demo. Builds the seed-7 catalogue locally and never calls a model API."""
from __future__ import annotations

from dataclasses import dataclass

from .agentic.guard import VERDICT_PLAIN, groundedness_guard
from .corpus import render_corpus
from .env.agents import ToolAgent
from .env.harness import ABSTAIN_ANSWER, RAGAgent
from .retrieval.graph import EntityLinker
from .retrieval.index import InvertedIndex
from .text.preprocess import scrub_pii
from .world import World, build_world

# Published offline run, seed 7. See reports/REPORT.md. No paid-model numbers.
SCORECARD = {
    "seed": 7,
    "questions": 228,
    "reader_accuracy": 0.4868,
    "reader_with_perfect_search": 0.5263,
    "comparison_accuracy": 0.0,
    "aggregation_accuracy": 0.0,
    "checker_accuracy": 1.0,
    "bias": {
        "baku_p_pos": 0.605,
        "ganja_p_pos": 0.44,
        "lankaran_p_pos": 0.44,
        "flip_before": 0.3075,
        "flip_cda": 0.0587,
        "flip_mask": 0.0,
        "acc_before": 0.8538,
        "acc_cda": 0.84,
        "acc_mask": 0.8438,
    },
    "pii_in": "Ping me at aysel.m@example.az or +994 50 123 45 67 about Sky 25.",
}

INVENTED = "Zen 99"


@dataclass
class KnowledgeBase:
    world: World
    docs: list
    reader: RAGAgent
    by_id: dict


def load_kb(seed: int = 7) -> KnowledgeBase:
    world = build_world(seed)
    docs = render_corpus(world, seed)
    index = InvertedIndex().build(docs)
    linker = EntityLinker(world.graph())
    return KnowledgeBase(
        world=world,
        docs=docs,
        reader=RAGAgent(index, docs, linker),
        by_id={d.id: d for d in docs},
    )


def example_questions(world: World) -> list[tuple[str, str]]:
    plans = sorted(world.plans, key=lambda p: (p.price_azn, p.name))
    cheap, dear = plans[0], plans[-1]
    return [
        ("Look up a price", f"How many AZN per month does the {cheap.name} plan cost?"),
        ("Which plan is cheaper?", f"Out of {cheap.name} or {dear.name}, which costs the least monthly?"),
        ("Ask for something we don't sell", "What is the monthly price of the 6G unlimited plan?"),
    ]


def ask(kb: KnowledgeBase, question: str) -> dict:
    """Run the single-passage reader and the tool assistant, then the guard."""
    reader_answer, _ = kb.reader.act(question)
    agent = ToolAgent(kb.reader.r, kb.docs, kb.reader.linker)
    tool_answer, doc_ids = agent.act(question)
    observations = "\n".join(kb.by_id[i].text for i in doc_ids if i in kb.by_id)
    final, verdict = groundedness_guard(question, tool_answer, observations)
    invented_final, invented_verdict = groundedness_guard(question, INVENTED, observations)
    return {
        "question": question,
        "reader": reader_answer,
        "tool": tool_answer,
        "shown": final,
        "guard": verdict,
        "guard_plain": VERDICT_PLAIN[verdict],
        "invented": INVENTED,
        "invented_shown": invented_final,
        "invented_guard": invented_verdict,
        "invented_plain": VERDICT_PLAIN[invented_verdict],
        "refused": final == ABSTAIN_ANSWER,
    }


def pii_example() -> dict:
    raw = SCORECARD["pii_in"]
    return {"in": raw, "out": scrub_pii(raw)}
