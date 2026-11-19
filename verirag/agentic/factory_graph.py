"""LangGraph version of the eval-task factory loop. Every check is an MCP tool call.

  START → generate ──none──────────────────────────────────────────────► END (no_instance)
             │
             ├─ skip paraphrase ─────────────────────────┐
             ▼                                           ▼
         paraphrase (LLM) → verify (MCP) ──ok──────► critic (MCP qc_check) ──► END (accepted | rejected)
             ▲               │  issues & attempts left        ▲
             └───────────────┘                                │
                             └─ issues & no attempts → fallback (template wording)

State carries the full audit trail (`trace`), so every accepted or rejected item can be explained.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..synth.agents import RuleBasedLLM, load_prompt
from .mcp_client import tool_json


class FactoryState(TypedDict, total=False):
    cell: list
    seed: int
    split: str
    task: dict | None
    original_question: str
    attempts: int
    issues: list
    status: str
    trace: list


def _paraphraser():
    if os.getenv("VERIRAG_USE_LLM") == "1" and os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=os.getenv("VERIRAG_MODEL", "claude-haiku-5-5"), temperature=0.7, max_tokens=120)
        return "anthropic", lambda prompt: llm.invoke(prompt).content.strip().splitlines()[0]
    rb = RuleBasedLLM(seed=0)
    return rb.name, rb.complete


def build_factory_graph(tools: dict, max_retries: int = 2, paraphrase_rate: float = 0.5):
    backend, para = _paraphraser()
    prompt, version = load_prompt("paraphrase")

    async def generate(s: FactoryState):
        skill, domain, diff = s["cell"]
        t = tool_json(await tools["generate_task"].ainvoke(
            {"skill": skill, "domain": domain, "difficulty": diff, "split": s.get("split", "eval"), "seed": s["seed"]}))
        if not t:
            return {"task": None, "status": "no_instance", "trace": [{"node": "generate", "result": None}]}
        return {"task": t, "original_question": t["question"], "attempts": 0,
                "trace": [{"node": "generate", "template": t["template_id"]}]}

    def after_generate(s: FactoryState):
        if s.get("task") is None:
            return END
        h = int(hashlib.md5(f"{s['seed']}{s['cell']}".encode()).hexdigest(), 16) % 100
        return "paraphrase" if h < paraphrase_rate * 100 else "critic"

    def paraphrase(s: FactoryState):
        out = para(prompt.format(question=s["original_question"]))
        t = {**s["task"], "question": out, "generator": f"fact_template+{backend}", "prompt_version": version}
        return {"task": t, "attempts": s["attempts"] + 1, "trace": s["trace"] + [{"node": "paraphrase", "out": out}]}

    async def verify(s: FactoryState):
        issues = tool_json(await tools["verify_paraphrase"].ainvoke(
            {"original": s["original_question"], "rewritten": s["task"]["question"], "answer": s["task"]["answer"]}))
        return {"issues": issues, "trace": s["trace"] + [{"node": "verify", "issues": issues}]}

    def after_verify(s: FactoryState):
        if not s["issues"]:
            return "critic"
        return "paraphrase" if s["attempts"] <= max_retries else "fallback"

    def fallback(s: FactoryState):
        t = {**s["task"], "question": s["original_question"], "generator": "fact_template", "prompt_version": None}
        return {"task": t, "trace": s["trace"] + [{"node": "fallback"}]}

    async def critic(s: FactoryState):
        issues = tool_json(await tools["qc_check"].ainvoke({"task_json": json.dumps(s["task"])}))
        return {"issues": issues, "status": "rejected" if issues else "accepted",
                "trace": s["trace"] + [{"node": "critic", "issues": issues}]}

    g = StateGraph(FactoryState)
    for name, fn in [("generate", generate), ("paraphrase", paraphrase), ("verify", verify),
                     ("fallback", fallback), ("critic", critic)]:
        g.add_node(name, fn)
    g.add_edge(START, "generate")
    g.add_conditional_edges("generate", after_generate, {"paraphrase": "paraphrase", "critic": "critic", END: END})
    g.add_edge("paraphrase", "verify")
    g.add_conditional_edges("verify", after_verify, {"critic": "critic", "paraphrase": "paraphrase", "fallback": "fallback"})
    g.add_edge("fallback", "critic")
    g.add_edge("critic", END)
    return g.compile()
