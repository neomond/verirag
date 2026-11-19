# LangGraph + MCP layer

## Factory graph (generate → paraphrase → verify → critic, all checks over MCP)

- runs: **152**, status: `{'accepted': 151, 'no_instance': 1}`, unique accepted: **148**, 0.95 s
- node visits: `{'generate': 152, 'critic': 151, 'paraphrase': 78, 'verify': 78}`

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	generate(generate)
	paraphrase(paraphrase)
	verify(verify)
	fallback(fallback)
	critic(critic)
	__end__([<p>__end__</p>]):::last
	__start__ --> generate;
	fallback --> critic;
	generate -.-> __end__;
	generate -.-> critic;
	generate -.-> paraphrase;
	paraphrase --> verify;
	verify -.-> critic;
	verify -.-> fallback;
	verify -.-> paraphrase;
	critic --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## QA graph (agent ⇄ MCP ToolNode → groundedness guard) — model `scripted-policy`

- overall: `{'n': 228, 'accuracy': 1.0, 'retrieval_recall': 1.0}`
- avg tool calls per question: **3.44** (max 7), 4.49 s total
- guard verdicts: `{'ok_grounded': 130, 'ok_bool': 37, 'ok_derived': 13, 'abstained': 48}`

| skill | n | accuracy | retrieval_recall |
|---|---|---|---|
| lookup | 54 | 1.0 | 1.0 |
| boolean | 36 | 1.0 | 1.0 |
| comparison | 36 | 1.0 | 1.0 |
| multi_hop | 23 | 1.0 | 1.0 |
| aggregation | 31 | 1.0 | 1.0 |
| unanswerable | 48 | 1.0 | 1.0 |

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools<hr/><small><em>__tools = search, link_entities, get_entity_doc, scan_docs, corpus_contains</em></small>)
	guard(guard)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> guard;
	agent -.-> tools;
	tools --> agent;
	guard --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
