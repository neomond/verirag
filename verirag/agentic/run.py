"""Run the LangGraph + MCP layer end to end:   python -m verirag.agentic.run [--n 228]

1. Factory graph: produce tasks with the LangGraph loop (all checks via MCP tools)
2. QA graph: answer the curated eval set (reports/eval_set.jsonl) inside VerifiableEnv
3. Write reports/langgraph_report.json, reports/LANGGRAPH.md and Mermaid diagrams of both graphs
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from ..env.harness import VerifiableEnv
from ..synth.schema import Task, load_taxonomy
from .factory_graph import build_factory_graph
from .mcp_client import verirag_tools
from .qa_graph import answer, build_qa_graph, get_chat_model


async def main(eval_path: str, out: str, n: int | None, seed: int, per_cell: int):
    outp = Path(out)
    tasks = [Task.model_validate_json(l) for l in Path(eval_path).read_text().splitlines()[1:]]
    tasks = tasks[:n] if n else tasks
    R = {}
    async with verirag_tools(seed) as tools:
        # 1 ── factory graph -------------------------------------------------------------------
        fg = build_factory_graph(tools)
        cells = load_taxonomy()["cells"]
        inputs = [{"cell": list(c), "seed": 1000 + i * 17 + j, "split": "eval", "trace": []}
                  for i, c in enumerate(cells) for j in range(per_cell)]
        t0 = time.perf_counter()
        results = await fg.abatch(inputs, {"max_concurrency": 8})
        dt = time.perf_counter() - t0
        status = Counter(r.get("status", "no_instance") for r in results)
        nodes = Counter(step["node"] for r in results for step in r.get("trace", []))
        R["factory_graph"] = {"runs": len(results), "status": dict(status), "node_visits": dict(nodes),
                              "unique_accepted": len({r["task"]["question"] for r in results if r.get("status") == "accepted"}),
                              "seconds": round(dt, 2), "example_trace": next(
                                  (r["trace"] for r in results if any(s["node"] == "fallback" for s in r["trace"])), None)}
        print("[factory_graph]", {k: v for k, v in R["factory_graph"].items() if k != "example_trace"}, flush=True)

        # 2 ── QA graph inside the verifiable environment -------------------------------------
        model = get_chat_model()
        qa = build_qa_graph(list(tools.values()), model)
        env = VerifiableEnv(tasks)
        obs, done, guards, calls = env.reset(), False, Counter(), []
        t0 = time.perf_counter()
        while not done:
            res = await answer(qa, obs["question"])
            guards[res["guard"]] += 1
            calls.append(res["tool_calls"])
            obs, _, done, _ = env.step(res["answer"], res["retrieved"])
        s = env.summary()
        R["qa_graph"] = {"model": getattr(model, "_llm_type", type(model).__name__), "summary": s,
                         "guard_verdicts": dict(guards), "avg_tool_calls": round(sum(calls) / len(calls), 2),
                         "max_tool_calls": max(calls), "seconds": round(time.perf_counter() - t0, 2)}
        print("[qa_graph]", R["qa_graph"]["model"], s["overall"], "avg tool calls", R["qa_graph"]["avg_tool_calls"],
              dict(guards), flush=True)

        # 3 ── artefacts --------------------------------------------------------------------------
        (outp / "graphs").mkdir(parents=True, exist_ok=True)
        (outp / "graphs" / "qa_graph.mmd").write_text(qa.get_graph().draw_mermaid())
        (outp / "graphs" / "factory_graph.mmd").write_text(fg.get_graph().draw_mermaid())
    (outp / "langgraph_report.json").write_text(json.dumps(R, indent=1, default=str))
    write_md(R, outp / "LANGGRAPH.md", outp)
    return R


def write_md(R, path, outp):
    f, q = R["factory_graph"], R["qa_graph"]
    skills = q["summary"]["skill"]
    L = ["# LangGraph + MCP layer", "",
         "## Factory graph (generate → paraphrase → verify → critic, all checks over MCP)", "",
         f"- runs: **{f['runs']}**, status: `{f['status']}`, unique accepted: **{f['unique_accepted']}**, {f['seconds']} s",
         f"- node visits: `{f['node_visits']}`", "",
         "```mermaid", (outp / "graphs" / "factory_graph.mmd").read_text().strip(), "```", "",
         f"## QA graph (agent ⇄ MCP ToolNode → groundedness guard) — model `{q['model']}`", "",
         f"- overall: `{q['summary']['overall']}`",
         f"- avg tool calls per question: **{q['avg_tool_calls']}** (max {q['max_tool_calls']}), {q['seconds']} s total",
         f"- guard verdicts: `{q['guard_verdicts']}`", "",
         "| skill | n | accuracy | retrieval_recall |", "|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['accuracy']} | {v['retrieval_recall']} |" for k, v in skills.items()]
    L += ["", "```mermaid", (outp / "graphs" / "qa_graph.mmd").read_text().strip(), "```", ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="reports/eval_set.jsonl")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--per-cell", type=int, default=4)
    a = ap.parse_args()
    asyncio.run(main(a.eval, a.out, a.n, a.seed, a.per_cell))
