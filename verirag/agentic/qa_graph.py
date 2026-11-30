"""LangGraph QA agent that answers customer questions using VeriRAG's MCP tools.

           ┌───────────┐  tool calls   ┌──────────────┐
  START ─► │   agent   │ ────────────► │ tools (MCP)  │
           │ (LLM)     │ ◄──────────── │  ToolNode    │
           └─────┬─────┘  observations └──────────────┘
                 │ final answer
                 ▼
           ┌───────────┐
           │  guard    │  groundedness check: the answer must be supported by tool
           └─────┬─────┘  observations, or the agent is forced to abstain
                 ▼
                END

The `agent` node is any LangChain chat model with tool calling:
  * ChatAnthropic (when VERIRAG_USE_LLM=1 and ANTHROPIC_API_KEY is set), or
  * ScriptedPolicyModel: an offline, deterministic stand-in that runs ToolAgent's
    policy, but gets every fact by emitting real tool calls that go through MCP.
    That keeps CI reproducible while the graph, tool node and MCP transport are all real.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from ..env.agents import NeedTool, ToolAgent
from .guard import AGG_CUES, groundedness_guard  # noqa: F401  (re-exported for existing imports)
from .mcp_client import tool_text

__all__ = ["AGG_CUES", "groundedness_guard"]

SYSTEM = """You are Nimbus Telecom's support assistant. Answer ONLY from tool results.
Tools: search, link_entities, get_entity_doc, scan_docs, corpus_contains.
Strategy: link entities in the question -> read their documents -> for comparisons read every option,
for counts/totals use scan_docs -> answer with just the value (number, name, yes/no).
If the knowledge base does not contain the answer, reply exactly: UNANSWERABLE."""

class QAState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    answer: str
    guard: str
    steps: int


# ----------------------------------------------------------------------------- offline policy model
class _CacheBackend:
    """ToolAgent backend that only knows what earlier tool calls returned in this conversation."""

    def __init__(self, cache: dict):
        self.cache = cache

    def _get(self, name, args):
        key = (name, json.dumps(args, sort_keys=True))
        if key not in self.cache:
            raise NeedTool(name, args)
        return self.cache[key]

    def search(self, query, k=5):
        return self._get("search", {"query": query, "k": k})

    def link(self, text):
        return self._get("link_entities", {"text": text})

    def doc(self, entity):
        return self._get("get_entity_doc", {"entity_id": entity})

    def scan(self, kind, contains=None):
        return self._get("scan_docs", {"kind": kind, "contains": contains})

    def contains(self, term):
        return self._get("corpus_contains", {"term": term})


class ScriptedPolicyModel(BaseChatModel):
    """Deterministic tool-calling chat model: replays ToolAgent's policy as one tool call per turn."""

    @property
    def _llm_type(self) -> str:
        return "scripted-policy"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw) -> ChatResult:
        question = next(m.content for m in messages if isinstance(m, HumanMessage))
        calls = {tc["id"]: tc for m in messages if isinstance(m, AIMessage) for tc in (m.tool_calls or [])}
        cache = {}
        for m in messages:
            if isinstance(m, ToolMessage) and m.tool_call_id in calls:
                tc = calls[m.tool_call_id]
                try:
                    cache[(tc["name"], json.dumps(tc["args"], sort_keys=True))] = json.loads(tool_text(m.content))
                except json.JSONDecodeError:
                    cache[(tc["name"], json.dumps(tc["args"], sort_keys=True))] = None
        try:
            answer, _ = ToolAgent(backend=_CacheBackend(cache)).act(question)
            msg = AIMessage(content=answer)
        except NeedTool as need:
            msg = AIMessage(content="", tool_calls=[{"name": need.name, "args": need.tool_args,
                                                     "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def get_chat_model():
    if os.getenv("VERIRAG_USE_LLM") == "1" and os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.getenv("VERIRAG_MODEL", "claude-haiku-5-5"), temperature=0, max_tokens=300)
    return ScriptedPolicyModel()


# ----------------------------------------------------------------------------- guard
def _observations(messages) -> str:
    return "\n".join(tool_text(m.content) for m in messages if isinstance(m, ToolMessage))


# ----------------------------------------------------------------------------- graph
def build_qa_graph(tools: list, model=None, max_steps: int = 24):
    kb_tools = [t for t in tools if t.name in {"search", "link_entities", "get_entity_doc", "scan_docs", "corpus_contains"}]
    llm = (model or get_chat_model()).bind_tools(kb_tools)

    async def agent(state: QAState):
        msgs = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in msgs) and not isinstance(llm, ScriptedPolicyModel):
            msgs = [SystemMessage(SYSTEM)] + msgs
        resp = await llm.ainvoke(msgs)
        return {"messages": [resp], "steps": state.get("steps", 0) + 1}

    def route(state: QAState):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state.get("steps", 0) < max_steps:
            return "tools"
        return "guard"

    def guard(state: QAState):
        last = state["messages"][-1]
        raw = last.content if not getattr(last, "tool_calls", None) else ""  # step budget exhausted -> abstain
        if isinstance(raw, list):
            raw = "".join(b.get("text", "") for b in raw if isinstance(b, dict))
        final, verdict = groundedness_guard(state["question"], raw, _observations(state["messages"]))
        return {"answer": final, "guard": verdict}

    g = StateGraph(QAState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(kb_tools))
    g.add_node("guard", guard)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "guard": "guard"})
    g.add_edge("tools", "agent")
    g.add_edge("guard", END)
    return g.compile()


def retrieved_doc_ids(messages) -> list[str]:
    ids = []
    for m in messages:
        if isinstance(m, ToolMessage):
            ids += re.findall(r'"doc_id": "([^"]+)"', tool_text(m.content))
    return list(dict.fromkeys(ids))[:10]


async def answer(graph, question: str) -> dict[str, Any]:
    out = await graph.ainvoke({"messages": [HumanMessage(question)], "question": question, "steps": 0},
                              {"recursion_limit": 60})
    n_calls = sum(len(m.tool_calls or []) for m in out["messages"] if isinstance(m, AIMessage))
    return {"answer": out["answer"], "guard": out["guard"], "tool_calls": n_calls,
            "retrieved": retrieved_doc_ids(out["messages"])}
