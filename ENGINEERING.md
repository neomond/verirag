# Engineering notes

Buyer-facing summary, the live demo, and the published scorecard are in [README.md](README.md).
Live app: [verirag-mm98vvktebrnhef4tcdfez.streamlit.app](https://verirag-mm98vvktebrnhef4tcdfez.streamlit.app).
This file is the job-application map: how each requirement is covered, the architecture, and the interview stories.

# VeriRAG — a verifiable synthetic-evaluation factory for retrieval & NLP systems

VeriRAG generates **verifiable** evaluation and training tasks for a telecom customer-support
assistant, curates them for **taxonomy coverage**, guards them against **contamination**, grades
systems automatically inside a **gym-style environment**, and audits the NLP models for **bias**.
Everything runs offline in ~20 seconds on a laptop CPU.

```bash
pip install -r requirements.txt
python -m verirag.pipeline          # full run -> reports/REPORT.md, report.json, eval_set.jsonl
pytest -q                           # 59 tests (incl. MCP + LangGraph integration)
python -m verirag.agentic.run       # LangGraph agents over MCP -> reports/LANGGRAPH.md
VERIRAG_USE_LLM=1 ANTHROPIC_API_KEY=... python -m verirag.agentic.run  # same graphs, Claude as the agent/paraphraser
```

## Key design decision

> **The program owns the truth. The LLM only writes the wording.**

The knowledge base is rendered from a structured world (plans, devices, regions, outages, plus a
knowledge graph). So every answer and every evidence span is computed by code, and any task can be
checked mechanically. LLMs paraphrase questions, and a deterministic verifier rejects any rewrite
that changes an entity, a number or a meaning-critical term.

```mermaid
flowchart TB
  world["world<br/>typed facts + knowledge graph"] -->|render| corpus["corpus<br/>142 docs, 60 hard-negative distractors"]

  corpus --> bm25["BM25 inverted index"]
  corpus --> dense["BPE → PyTorch dense"]
  corpus --> kg["KG + PageRank"]

  bm25 --> ltr["hybrid LTR ranker"]
  dense --> ltr
  kg --> ltr

  subgraph agentloop["Agent loop"]
    direction LR
    planner[Planner] --> generator[Generator] --> paraphraser[Paraphraser]
    paraphraser --> verifier[Verifier] --> critic["Critic (QC)"]
    verifier -->|repair| planner
  end

  agentloop --> train[train pool]
  agentloop --> eval[eval pool]

  eval -->|coverage-optimal greedy curation| env[VerifiableEnv]
  eval -->|"contamination: detect + clean"| train
  train --> retrievers[train retrievers]
  env <--> agents[agents]
```

## Results (seed 7, `reports/REPORT.md`)

| What | Result |
|---|---|
| Task throughput | ~1,500 verifiable tasks in under 1 s, 38 taxonomy cells |
| Coverage-optimal curation (greedy submodular vs random, same 228-item budget) | **97% vs 79%** weighted coverage; 34 vs 21 cells at target |
| Paraphrase verifier vs injected LLM errors | **100% recall**, ~94% precision |
| Contamination detection on planted leaks (verbatim + paraphrased) | precision **0.88**, recall **1.0** (answer-agnostic ablation: precision 0.58) |
| Why decontamination matters | dense retriever trained on leaked data: nDCG@10 on leaked items **0.78 → 0.98** (inflated) |
| Dense retriever trained only on synthetic pairs | nDCG@10 **0.05 → 0.70** vs untrained |
| Learned hybrid ranker (BM25 + dense + PageRank + entity-link features) | nDCG@10 **0.93** vs BM25 0.91, MRR 0.95 |
| Grader meta-tests (self-consistency / robustness / discrimination) | 1.0 / 1.0 / 1.0 over 1,056 checks |
| QC fault injection (bad spans, phantom gold docs, answer leaks, formatting) | **100%** caught |
| Environment: extractive RAG reader vs tool-using agent | 49% vs 100%. Single-passage reading scores 0% on comparison and aggregation, and the oracle-retrieval ablation shows the reader, not retrieval, is the bottleneck |
| Bias: counterfactual region-swap flip rate of the sentiment model | **31% → 6%** with CDA, **0%** with entity masking, for about 1 pt of accuracy |

## Agentic layer: LangGraph + LangChain + MCP

```mermaid
flowchart TB
  subgraph mcp["MCP server — verirag/mcp_server.py, stdio"]
    kb["KB tools<br/>search · link_entities · get_entity_doc · scan_docs · corpus_contains"]
    factory_tools["Factory tools<br/>taxonomy_cells · generate_task · verify_paraphrase · qc_check · grade_answer"]
  end

  adapters["langchain-mcp-adapters<br/>one persistent session"] --> mcp

  subgraph qa["QA graph (LangGraph)"]
    direction LR
    qa_agent[agent] <--> qa_tools["ToolNode (MCP)"]
    qa_agent --> qa_guard[guard] --> qa_end[END]
  end

  subgraph factory["Factory graph (LangGraph)"]
    direction LR
    gen[generate] --> para[paraphrase]
    para --> ver[verify]
    ver -->|ok| critic[critic]
    ver -->|retry| para
    ver -->|give up| fallback[fallback]
    fallback --> critic
    critic --> fac_end[END]
  end

  qa --> adapters
  factory --> adapters
```

**Factory graph** (`agentic/factory_graph.py`): generate → paraphrase ⇄ verify, with repair, template fallback, and critic.

```mermaid
flowchart TD
  start([start]) --> generate
  generate -.->|no instance| end_fail([END])
  generate -.->|skip paraphrase| critic
  generate --> paraphrase
  paraphrase --> verify
  verify -->|accepted| critic
  verify -->|repair| paraphrase
  verify -->|fallback| fallback
  fallback --> critic
  critic --> end_ok([END])
```

**QA graph** (`agentic/qa_graph.py`): ReAct loop over MCP tools, then a groundedness guard.

```mermaid
flowchart TD
  start([start]) --> agent
  agent -->|tool call| tools["tools<br/>search, link_entities, get_entity_doc,<br/>scan_docs, corpus_contains"]
  tools --> agent
  agent -->|final answer| guard
  guard --> end_ok([END])
```

- **One tool contract, three consumers.** `ToolAgent`, the LangGraph agent, and any external MCP
  client (Claude Desktop, Cursor) all use the same functions. `LocalBackend` is the in-process
  implementation and `mcp_server.py` exposes the same functions over MCP.
- **QA graph** (`agentic/qa_graph.py`): a ReAct loop, where the LLM picks tools and LangGraph's
  `ToolNode` runs them over MCP. A **groundedness guard** node then checks the answer: it must
  appear in what the tools returned, or be a bare computed number for a count/total question.
  Otherwise the agent is forced to abstain. There's also a step budget, and the graders are kept
  away from the agent so it can't see labels.
- **Factory graph** (`agentic/factory_graph.py`): the data-generation loop as a state machine.
  It has conditional edges for repair, a fallback to template wording, and an audit trail per item.
  Every check is an MCP call.
- **Swappable model.** `ChatAnthropic` when `VERIRAG_USE_LLM=1`. Otherwise `ScriptedPolicyModel`
  is used: a deterministic `BaseChatModel` that emits *one real tool call per turn* and answers only
  from what MCP returns. CI stays reproducible while the graph, tool node and MCP transport are all
  real code.
- **Results (offline policy model):** 228/228 on the curated eval set inside `VerifiableEnv`,
  averaging **3.4 MCP tool calls per question**. Guard verdicts: 130 grounded, 37 yes/no,
  13 derived, 48 abstained, i.e. every unanswerable item. The factory graph produced 151 accepted
  items from 152 runs in under 1 s.
- **Bug the tests caught:** the first guard let "Zen 99" through as a "derived number" on a
  "which is cheapest" question. Now only bare numbers can count as derived.

Use the MCP server from Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"verirag": {"command": "python", "args": ["-m", "verirag.mcp_server"],
                            "cwd": "/path/to/verirag"}}}
```

## How each requirement is covered

| Requirement | Where | Evidence |
|---|---|---|
| **TensorFlow / PyTorch / scikit-learn** | `retrieval/dense.py` (PyTorch dual encoder, InfoNCE with in-batch negatives), `nlp/sentiment.py` (PyTorch fastText + sklearn TF-IDF/LR), `retrieval/ltr.py` (sklearn GBDT ranker) | loss curve and metrics in the report |
| **Information retrieval: indexing, querying, ranking** | `retrieval/index.py`: inverted index, postings, field boosting, term-at-a-time BM25, heap top-k. `ltr.py`: candidate generation → features → learned rerank, plus RRF. `metrics.py`: Recall@k, MRR, nDCG | retrieval table across 5 systems |
| **Data structures & algorithms, graph theory, optimisation** | `retrieval/graph.py`: PageRank by power iteration, BFS shortest paths for multi-hop generation, longest-match entity linking. `quality/coverage.py`: budgeted max-coverage with greedy (1−1/e) submodular selection. `quality/contamination.py`: MinHash plus LSH banding. `text/bpe.py`: BPE merges | greedy vs random coverage, LSH candidate counts |
| **NLP: preprocessing, tokenisation, sentiment** | `text/preprocess.py` (Unicode normalisation, regex tokeniser, stop-words, stemmer, PII scrubbing), `text/bpe.py` (sub-word tokenizer trained from scratch), `nlp/sentiment.py` | sentiment and bias tables |
| **Integrate AI tools to redesign workflows, measurable impact** | `synth/agents.py`: hand-writing eval items becomes an agentic factory with measured throughput, verifier precision/recall, reject reasons, and coverage gains | report §1–2 |
| **Responsible / ethical AI** | `responsible/bias.py`: counterfactual audit, P(pos) gap by region, two mitigations compared, risk register. `preprocess.scrub_pii`. Unanswerable task family to measure hallucination and abstention | report §7 |
| **Ongoing AI skill development: prompt/context engineering, agent orchestration** | versioned prompts in `prompts/`; **LangGraph** state machines (QA ReAct agent with guard, factory loop with repair edges); **MCP** server with 10 tools consumed through **langchain-mcp-adapters**; system prompt for tool use in `qa_graph.py` | `LANGGRAPH.md`, Mermaid graphs, `test_agentic.py` |
| **Solving ambiguous problems, proposing improvements** | the environment surfaced real data bugs, which were then fixed and guarded by regression checks (see below) | git history / tests |
| **Pipelines that generate synthetic training data or eval tasks** | `synth/generators.py`: 6 skills × 4 domains × 3 difficulties, disjoint train/eval phrasing pools, evidence spans per item | `eval_set.jsonl`, `train_set.jsonl` |
| **Verifiable environments & QC: harnesses, graders, contamination, taxonomy coverage** | `env/harness.py` (gym-style `reset/step`, answer and retrieval reward, slice metrics), `quality/graders.py` (typed graders plus meta-tests), `quality/checks.py`, `quality/contamination.py` (n-gram, MinHash LSH, canary), `quality/coverage.py` | report §3, §5, §6 |

## Bugs the system caught (interview stories)

1. **Self-referential questions.** The environment showed the tool agent abstaining on "Does
   Mingachevir border Mingachevir?". The cause was a generator bug. I fixed the generator and added
   a `self_relation` QC rule so it can't come back.
2. **Entity-linking substring bug.** A test showed "Nova 100" linking to the real plan "Nova 10", so
   a fake-entity unanswerable item looked answerable. I switched to word-boundary longest-match
   linking.
3. **Verifier blind spot.** The verifier's own confusion matrix showed 30 missed corruptions, for
   example "…fastest on average?" → "…fastest on it?". I added protected domain terms and a
   dangling-pronoun check, which brought recall to 100%. This deliberately trades some precision:
   a wrong eval item costs much more than a discarded paraphrase.
4. **Template-sibling false positives in contamination.** The answer-agnostic detector flagged
   items that only shared a template. Making the detector answer-aware raised precision from
   0.58 to 0.88 at the same recall.

## Honest limitations

- The world is synthetic, which is what makes it verifiable. The method carries over to real KBs
  wherever answers can be computed from structured sources (product catalogues, tariff tables,
  incident logs).
- The default "LLM" is a deterministic rule-based stand-in that injects errors, so the run is
  reproducible without an API key. Set `VERIRAG_USE_LLM=1` to use Claude.
- `ToolAgent` is a reference solver. Its 100% score is a **solvability check** (every item can be
  answered from the corpus alone), not a claim about model quality. It was debugged on seed 7 and
  also scores 100% on held-out seed 13, but it shares the templates.
- Next steps: an LLM-as-judge for free-text answers, with agreement measured against the exact
  graders; difficulty calibration with IRT; adversarial paraphrase generation.

## Layout

```
verirag/
  world.py, corpus.py            structured world → documents, reviews
  text/       preprocess.py, bpe.py
  retrieval/  index.py, dense.py, graph.py, ltr.py, metrics.py
  synth/      schema.py, generators.py, agents.py
  quality/    graders.py, checks.py, contamination.py, coverage.py
  responsible/bias.py
  env/        harness.py, agents.py
  agentic/    mcp_client.py, qa_graph.py, factory_graph.py, run.py   (LangGraph + MCP)
  mcp_server.py
  pipeline.py, report.py
configs/taxonomy.yaml   prompts/*.md   tests/   reports/
```
