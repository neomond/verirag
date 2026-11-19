"""Open one persistent stdio session to the VeriRAG MCP server and load its tools as LangChain tools."""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

KB_TOOLS = {"search", "link_entities", "get_entity_doc", "scan_docs", "corpus_contains"}
FACTORY_TOOLS = {"taxonomy_cells", "generate_task", "verify_paraphrase", "qc_check", "grade_answer"}


def server_config(seed: int = 7) -> dict:
    return {"verirag": {"command": sys.executable, "args": ["-m", "verirag.mcp_server"], "transport": "stdio",
                        "env": {"VERIRAG_SEED": str(seed), "PYTHONPATH": "."}}}


@asynccontextmanager
async def verirag_tools(seed: int = 7):
    """Yield {name: tool}. One subprocess for the whole run, instead of one per tool call."""
    client = MultiServerMCPClient(server_config(seed))
    async with client.session("verirag") as session:
        tools = await load_mcp_tools(session)
        yield {t.name: t for t in tools}


def tool_text(result) -> str:
    """Normalise adapter output (str | list of content blocks | (content, artifact)) to text."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
    return str(result)


def tool_json(result):
    txt = tool_text(result)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return txt
