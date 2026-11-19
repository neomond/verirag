"""VeriRAG MCP server — exposes the knowledge base and the eval-factory as MCP tools.

    python -m verirag.mcp_server            # stdio transport (Claude Desktop, LangGraph, any MCP client)

Tool groups
  Knowledge-base tools (for QA agents):  search, link_entities, get_entity_doc, scan_docs, corpus_contains
  Eval-factory tools  (for data agents): taxonomy_cells, generate_task, verify_paraphrase, qc_check, grade_answer

`grade_answer` needs the gold task, so it is a factory/evaluator tool. QA agents are never handed it,
which keeps the system under test from seeing labels.
All tools return JSON strings, so any client can parse them the same way.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

from mcp.server.fastmcp import FastMCP

from .corpus import render_corpus
from .env.agents import LocalBackend
from .quality.checks import QualityChecker
from .quality.graders import grade
from .retrieval.graph import EntityLinker
from .retrieval.index import InvertedIndex
from .synth.agents import verify_paraphrase as _verify
from .synth.generators import TaskFactory
from .synth.schema import Task, load_taxonomy
from .world import build_world

SEED = int(os.getenv("VERIRAG_SEED", "7"))
mcp = FastMCP("verirag", log_level="WARNING")


@lru_cache(maxsize=1)
def state():
    world = build_world(SEED)
    docs = render_corpus(world, SEED)
    linker = EntityLinker(world.graph())
    backend = LocalBackend(InvertedIndex().build(docs), docs, linker)
    names = [p.name for p in world.plans] + [d.name for d in world.devices] + [r.name for r in world.regions]
    return {"world": world, "backend": backend, "qc": QualityChecker(docs, linker), "names": names}


# ----------------------------------------------------------------------------- knowledge-base tools
@mcp.tool()
def search(query: str, k: int = 5) -> str:
    """BM25 search over the Nimbus Telecom knowledge base. Returns [{doc_id, score}] best first."""
    return json.dumps(state()["backend"].search(query, k))


@mcp.tool()
def link_entities(text: str) -> str:
    """Find known entities (plans, devices, regions, outages) mentioned in text. Returns entity ids
    such as "plan:sky-10", "device:arca-00", "region:Baku", "outage:012"."""
    return json.dumps(state()["backend"].link(text))


@mcp.tool()
def get_entity_doc(entity_id: str) -> str:
    """Return the source document for an entity id ({doc_id, title, text, kind}) or null if unknown."""
    return json.dumps(state()["backend"].doc(entity_id))


@mcp.tool()
def scan_docs(kind: str, contains: str | None = None) -> str:
    """List all documents of a kind (plan|device|region|outage), optionally only those whose text
    contains a substring. Use it for counting or aggregating across many documents."""
    return json.dumps(state()["backend"].scan(kind, contains))


@mcp.tool()
def corpus_contains(term: str) -> str:
    """True if any document mentions the term (case-insensitive). Use it to check a question is grounded."""
    return json.dumps(state()["backend"].contains(term))


# ----------------------------------------------------------------------------- eval-factory tools
@mcp.tool()
def taxonomy_cells() -> str:
    """List the valid (skill, domain, difficulty) cells of the evaluation taxonomy."""
    return json.dumps(load_taxonomy()["cells"])


@mcp.tool()
def generate_task(skill: str, domain: str, difficulty: str, split: str = "eval", seed: int = 0) -> str:
    """Programmatically generate one verifiable task (answer + evidence computed from the world)."""
    t = TaskFactory(state()["world"], split, seed).generate(skill, domain, difficulty)
    return t.model_dump_json() if t else "null"


@mcp.tool()
def verify_paraphrase(original: str, rewritten: str, answer: str) -> str:
    """Check that a rewritten question keeps every entity, number and meaning-critical term. Returns issues []."""
    return json.dumps(_verify(original, rewritten, answer, sorted(state()["names"], key=len, reverse=True)))


@mcp.tool()
def qc_check(task_json: str) -> str:
    """Run the QC suite (schema, evidence grounding, leakage, ambiguity, self-relation, format). Returns issues []."""
    try:
        t = Task.model_validate_json(task_json)
    except Exception as e:  # schema violation is itself a QC failure
        return json.dumps([f"schema:{type(e).__name__}"])
    return json.dumps(state()["qc"].check(t))


@mcp.tool()
def grade_answer(task_json: str, prediction: str) -> str:
    """Grade a prediction against a task with the typed automated grader. Returns {score, passed, reason}."""
    g = grade(Task.model_validate_json(task_json), prediction)
    return json.dumps({"score": g.score, "passed": g.passed, "reason": g.reason})


if __name__ == "__main__":
    mcp.run()  # stdio
