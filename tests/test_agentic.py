"""LangGraph + MCP integration tests (spawn the real MCP server over stdio)."""
import asyncio
import json

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_mcp_adapters")

from verirag.agentic.factory_graph import build_factory_graph  # noqa: E402
from verirag.agentic.mcp_client import verirag_tools, tool_json  # noqa: E402
from verirag.agentic.qa_graph import ScriptedPolicyModel, answer, build_qa_graph, groundedness_guard  # noqa: E402
from verirag.env.harness import ABSTAIN_ANSWER  # noqa: E402


def test_mcp_tools_and_graphs_end_to_end():
    async def run():
        async with verirag_tools() as T:
            assert {"search", "get_entity_doc", "qc_check", "grade_answer"} <= set(T)
            # factory graph over MCP
            fg = build_factory_graph(T)
            res = await fg.abatch([{"cell": ["multi_hop", "plan", "hard"], "seed": i, "trace": []} for i in range(4)])
            assert all(r["status"] == "accepted" for r in res)
            task = res[0]["task"]
            # QA graph answers the generated task, then the MCP grader scores it
            qa = build_qa_graph(list(T.values()), ScriptedPolicyModel())
            out = await answer(qa, task["question"])
            assert out["tool_calls"] >= 3  # link -> read plan -> read upgraded plan (multi-hop)
            g = tool_json(await T["grade_answer"].ainvoke({"task_json": json.dumps(task), "prediction": out["answer"]}))
            assert g["passed"], (task, out)
            # unanswerable -> abstain
            out = await answer(qa, "What is the 6G coverage in Baku?")
            assert out["answer"] == ABSTAIN_ANSWER
    asyncio.run(run())


def test_groundedness_guard_blocks_hallucinated_values():
    assert groundedness_guard("What is the price of Sky 10?", "99", "costs 8 AZN")[1] == "blocked_ungrounded"
    assert groundedness_guard("What is the price of Sky 10?", "8", "costs 8 AZN")[1] == "ok_grounded"
    assert groundedness_guard("How many outages in Baku?", "3", "Incident 001 ...")[1] == "ok_derived"
    assert groundedness_guard("Which is cheapest?", "Zen 99", "Sky 10 tariff")[0] == ABSTAIN_ANSWER
