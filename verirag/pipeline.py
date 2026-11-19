"""End-to-end pipeline:  python -m verirag.pipeline [--seed 7] [--out reports]

Stages
  1. Build world → corpus → reviews (PII-scrubbed)
  2. Index: BM25 inverted index, BPE vocab, knowledge graph + PageRank
  3. Agentic task factory → TRAIN pool and EVAL pool (verifiable, QC'd)
  4. Coverage-optimal curation of the eval set (greedy submodular vs random)
  5. Contamination: plant leaks, detect (n-gram + MinHash LSH), decontaminate
  6. Train dense retriever (PyTorch) + LTR reranker (sklearn) on synthetic data
  7. Retrieval eval (BM25 / dense / RRF / LTR) and contamination-inflation study
  8. Verifiable env: score RAG agents end-to-end, slice metrics
  9. Grader meta-tests + QC fault-injection catch rate
 10. Sentiment + responsible-AI bias audit & mitigation
 11. Reports: report.json, REPORT.md, released eval set with canary
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from .corpus import render_corpus, render_reviews
from .env.harness import VerifiableEnv, RAGAgent, OracleRetriever
from .env.agents import ToolAgent, LLMAgent
from .nlp.sentiment import SklearnSentiment, TorchSentiment
from .quality.checks import QualityChecker
from .quality.contamination import ContaminationDetector, precision_recall, CANARY
from .quality.coverage import coverage_report, greedy_select, random_select
from .quality.graders import meta_test_graders
from .responsible.bias import audit, mask_regions, cda, RISK_REGISTER
from .retrieval.dense import DenseRetriever
from .retrieval.graph import pagerank, EntityLinker
from .retrieval.index import InvertedIndex
from .retrieval.ltr import HybridRanker
from .retrieval.metrics import evaluate
from .synth.agents import Orchestrator, RuleBasedLLM, get_llm
from .synth.generators import TaskFactory
from .synth.schema import load_taxonomy, Evidence
from .text.bpe import BPETokenizer
from .text.preprocess import scrub_pii
from .world import build_world


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _C:
            def __enter__(self):
                self.s = time.perf_counter()

            def __exit__(self, *a):
                timer.t[name] = round(time.perf_counter() - self.s, 3)
        return _C()


def run(seed: int = 7, out: str = "reports", verbose: bool = True) -> dict:
    T = Timer()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    R: dict = {"seed": seed}
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)

    # 1 ── world / corpus ---------------------------------------------------------------------------
    with T("1_world"):
        world = build_world(seed)
        docs = render_corpus(world, seed)
        reviews = render_reviews(world, n=3000, seed=seed + 4)
        pii_demo = "Ping me at aysel.m@example.az or +994 50 123 45 67 about Sky 25."
        R["pii_scrub_example"] = {"in": pii_demo, "out": scrub_pii(pii_demo)}
    R["corpus"] = {"docs": len(docs), "by_kind": dict(Counter(d.kind for d in docs)), "reviews": len(reviews)}
    log(f"[1] corpus: {R['corpus']}")

    # 2 ── indexing ---------------------------------------------------------------------------------
    with T("2_index"):
        bm25 = InvertedIndex().build(docs)
        g = world.graph()
        pr = pagerank(g)
        linker = EntityLinker(g)
        bpe = BPETokenizer(num_merges=500).fit([f"{d.title} {d.text}" for d in docs])
    top_pr = sorted(pr.items(), key=lambda x: -x[1])[:5]
    R["index"] = {**bm25.stats(), "bpe_vocab": len(bpe), "graph_nodes": g.number_of_nodes(),
                  "graph_edges": g.number_of_edges(), "pagerank_top5": [(n, round(v, 4)) for n, v in top_pr]}
    log(f"[2] index: {R['index']}")

    # 3 ── synthetic task factory -------------------------------------------------------------------
    tax = load_taxonomy()
    cells, target = tax["cells"], tax["target_per_cell"]
    qc = QualityChecker(docs, linker)
    names = [p.name for p in world.plans] + [d.name for d in world.devices] + [r.name for r in world.regions]
    with T("3_generate"):
        train_llm, eval_llm = RuleBasedLLM(seed=seed), get_llm(seed + 1)
        train_orch = Orchestrator(TaskFactory(world, "train", seed), train_llm, qc, names, seed=seed)
        train_tasks = train_orch.run(cells, target=25, overgen=1.5)
        eval_orch = Orchestrator(TaskFactory(world, "eval", seed + 1), eval_llm, qc, names, seed=seed + 1)
        eval_pool = eval_orch.run(cells, target=target * 2, overgen=2.0)
    gen_time = T.t["3_generate"]
    R["generation"] = {
        "train_tasks": len(train_tasks), "eval_pool": len(eval_pool),
        "eval_counters": dict(eval_orch.counters), "train_counters": dict(train_orch.counters),
        "llm_backend": eval_llm.name, "prompt_version": eval_orch.prompt_version,
        "accepted_tasks_per_sec": round((len(train_tasks) + len(eval_pool)) / max(gen_time, 1e-6), 1),
    }
    if isinstance(eval_llm, RuleBasedLLM):
        inj = eval_llm.injected + train_llm.injected
        rej = eval_orch.counters["verifier_reject"] + train_orch.counters["verifier_reject"]
        R["generation"]["simulated_llm_errors"] = inj
        R["generation"]["verifier_rejections"] = rej
    log(f"[3] generated train={len(train_tasks)} eval_pool={len(eval_pool)} in {gen_time}s")

    # 4 ── coverage-optimal curation ----------------------------------------------------------------
    budget = target * len(cells)
    with T("4_curate"):
        eval_set = greedy_select(eval_pool, cells, target, budget)
        rand_set = random_select(eval_pool, len(eval_set), seed=seed)
    R["coverage"] = {"budget": budget, "greedy": coverage_report(eval_set, cells, target),
                     "random": coverage_report(rand_set, cells, target),
                     "pool": coverage_report(eval_pool, cells, target)}
    for k in ("greedy", "random"):
        R["coverage"][k].pop("empty_cells") if not R["coverage"][k]["empty_cells"] else None
    log(f"[4] coverage greedy={R['coverage']['greedy']['weighted_coverage']} "
        f"random={R['coverage']['random']['weighted_coverage']}")

    # 5 ── contamination ----------------------------------------------------------------------------
    rng = random.Random(seed)
    leaked = rng.sample(eval_set, max(1, len(eval_set) // 10))
    para = RuleBasedLLM(seed=99, error_rate=0.0)
    planted_train = []
    for i, t in enumerate(leaked):  # half verbatim copies, half paraphrased copies
        q = t.question if i % 2 == 0 else para.complete(f"Question: {t.question}\nRewritten:")
        planted_train.append(t.model_copy(update={"question": q, "id": t.id + "-leak"}))
    contaminated_train = train_tasks + planted_train
    with T("5_contamination"):
        det = ContaminationDetector([t.question for t in contaminated_train], [t.answer for t in contaminated_train])
        scan = det.scan([(t.id, t.question, t.answer) for t in eval_set])
        det_naive = ContaminationDetector([t.question for t in contaminated_train])  # answer-agnostic ablation
        pr_naive = precision_recall({t.id: det_naive.check(t.question)["contaminated"] for t in eval_set},
                                    {t.id for t in leaked})
        pr_c = precision_recall({k: v["contaminated"] for k, v in scan.items()}, {t.id for t in leaked})
        # decontaminate: drop any training item that is near an eval item
        rev = ContaminationDetector([t.question for t in eval_set], [t.answer for t in eval_set])
        clean_train = [t for t in contaminated_train if not rev.check(t.question, t.answer)["contaminated"]]
    R["contamination"] = {**pr_c, "answer_agnostic_ablation": pr_naive, "train_before": len(contaminated_train), "train_after_decontam": len(clean_train),
                          "removed": len(contaminated_train) - len(clean_train),
                          "planted_removed": sum(t.id.endswith("-leak") for t in contaminated_train)
                          - sum(t.id.endswith("-leak") for t in clean_train),
                          "canary_in_train": det.has_canary}
    log(f"[5] contamination: {pr_c}")

    # 6 ── train retrievers on synthetic data -------------------------------------------------------
    doc_by_id = {d.id: d for d in docs}

    def pairs_from(tasks):
        ps = [(t.question, f"{doc_by_id[d].title}. {doc_by_id[d].text}") for t in tasks for d in t.gold_docs]
        ps += [(d.title, f"{d.title}. {d.text}") for d in docs if d.kind != "distractor"]  # pseudo-queries
        return ps

    with T("6_train_dense"):
        dense_untrained = DenseRetriever(bpe, seed=seed).index(docs)
        dense = DenseRetriever(bpe, seed=seed)
        loss_hist = dense.fit(pairs_from(clean_train), epochs=10)
        dense.index(docs)
        dense_contam = DenseRetriever(bpe, seed=seed)
        dense_contam.fit(pairs_from(contaminated_train), epochs=10)
        dense_contam.index(docs)
    with T("6_train_ltr"):
        lt = [t for t in clean_train if t.gold_docs]
        hybrid = HybridRanker(bm25, dense, docs, pr, linker).fit([t.question for t in lt], [set(t.gold_docs) for t in lt])
    R["training"] = {"dense_pairs": len(pairs_from(clean_train)), "dense_loss_by_epoch": loss_hist,
                     "ltr_feature_importance": hybrid.feature_importance()}
    log(f"[6] dense loss {loss_hist[0]} -> {loss_hist[-1]}")

    # 7 ── retrieval evaluation ---------------------------------------------------------------------
    answerable = [t for t in eval_set if t.gold_docs]
    qrels = {t.id: set(t.gold_docs) for t in answerable}
    systems = {"bm25": bm25.search, "dense_untrained": dense_untrained.search, "dense_synthetic": dense.search,
               "rrf(bm25+dense)": hybrid.rrf, "ltr_hybrid": hybrid.search}
    with T("7_retrieval_eval"):
        R["retrieval"] = {name: evaluate({t.id: [d for d, _ in fn(t.question, 10)] for t in answerable}, qrels)
                          for name, fn in systems.items()}
        leak_ids = {t.id for t in leaked if t.gold_docs}
        sub = {k: v for k, v in qrels.items() if k in leak_ids}
        R["contamination"]["inflation_on_leaked_items"] = {
            "dense_clean_ndcg": evaluate({t.id: [d for d, _ in dense.search(t.question, 10)] for t in answerable}, sub)["ndcg@10"],
            "dense_contaminated_ndcg": evaluate({t.id: [d for d, _ in dense_contam.search(t.question, 10)] for t in answerable}, sub)["ndcg@10"]}
    for k, v in R["retrieval"].items():
        log(f"[7] {k:18s} {v}")

    # 8 ── verifiable environment -------------------------------------------------------------------
    with T("8_env"):
        R["env"] = {}
        agents = {
            "bm25_reader": RAGAgent(bm25, docs, linker),
            "ltr_hybrid_reader": RAGAgent(hybrid, docs, linker),
            "oracle_retrieval_reader": RAGAgent(OracleRetriever(eval_set), docs, linker),
            "tool_agent": ToolAgent(hybrid, docs, linker),
        }
        if LLMAgent.available():
            agents["llm_agent"] = LLMAgent(hybrid, docs)
        for name, agent in agents.items():
            R["env"][name] = VerifiableEnv(eval_set).run(agent)
    for k, v in R["env"].items():
        log(f"[8] {k:24s} {v['overall']}")

    # 9 ── grader meta-tests + QC fault injection ---------------------------------------------------
    with T("9_quality"):
        R["graders"] = meta_test_graders(eval_set)
        faults, caught = Counter(), Counter()
        for i, t in enumerate(rng.sample(eval_set, min(120, len(eval_set)))):
            kind = ["bad_span", "wrong_doc", "leak", "no_punct"][i % 4]
            if kind == "bad_span" and t.evidence:
                ev = [Evidence(doc_id=t.evidence[0].doc_id, span=t.evidence[0].span + " extra")] + t.evidence[1:]
                bad = t.model_copy(update={"evidence": ev})
            elif kind == "wrong_doc" and t.evidence:
                bad = t.model_copy(update={"gold_docs": t.gold_docs + ["doc:plan:ghost"]})
            elif kind == "leak" and t.answer_type == "string" and t.skill != "comparison":
                bad = t.model_copy(update={"question": t.question.rstrip("?") + f" (is it {t.answer}?)"})
            elif kind == "no_punct":
                bad = t.model_copy(update={"question": t.question.rstrip("?.") + " please"})
            else:
                continue
            faults[kind] += 1
            caught[kind] += bool(qc.check(bad))
        R["qc_fault_injection"] = {k: {"injected": faults[k], "caught": caught[k]} for k in faults}
        R["qc_fault_injection"]["catch_rate"] = round(sum(caught.values()) / max(sum(faults.values()), 1), 4)
    log(f"[9] graders {R['graders']['rates']}  QC catch rate {R['qc_fault_injection']['catch_rate']}")

    # 10 ── sentiment + bias ------------------------------------------------------------------------
    with T("10_bias"):
        tr_t, tr_y = [scrub_pii(r.text) for r in reviews], [r.label for r in reviews]
        fair = render_reviews(world, n=800, seed=seed + 50, bias_strength=0.4)
        te_t, te_y = [r.text for r in fair], [r.label for r in fair]
        base = SklearnSentiment().fit(tr_t, tr_y)
        R["bias"] = {"baseline_sklearn": audit(base, te_t, te_y),
                     "torch_fasttext": audit(TorchSentiment(seed=seed).fit(tr_t, tr_y), te_t, te_y)}
        masked = SklearnSentiment().fit([mask_regions(t) for t in tr_t], tr_y)
        R["bias"]["mitigation_entity_masking"] = audit(masked, te_t, te_y, preprocess=mask_regions)
        ct, cy = cda(tr_t, tr_y, k=3, seed=seed)
        R["bias"]["mitigation_cda"] = audit(SklearnSentiment().fit(ct, cy), te_t, te_y)
        R["bias"]["baseline_top_features"] = base.top_features()
    for k in ("baseline_sklearn", "torch_fasttext", "mitigation_entity_masking", "mitigation_cda"):
        b = R["bias"][k]
        log(f"[10] {k:26s} acc={b['balanced_accuracy']} flip={b['counterfactual_flip_rate']} gap={b['max_p_pos_gap']}")

    # 11 ── release artefacts -----------------------------------------------------------------------
    R["timings_sec"] = T.t
    R["risk_register"] = RISK_REGISTER
    with open(outp / "eval_set.jsonl", "w") as f:
        f.write(json.dumps({"_canary": CANARY, "_taxonomy_version": tax["version"], "_n": len(eval_set)}) + "\n")
        for t in eval_set:
            f.write(t.model_dump_json() + "\n")
    with open(outp / "train_set.jsonl", "w") as f:
        for t in clean_train:
            f.write(t.model_dump_json() + "\n")
    with open(outp / "trajectories_sample.json", "w") as f:
        rejected = [tr for tr in eval_orch.trajectories if not tr.accepted][:15]
        accepted = [tr for tr in eval_orch.trajectories if tr.accepted][:10]
        json.dump([{"cell": tr.cell, "accepted": tr.accepted, "steps": tr.steps} for tr in rejected + accepted], f, indent=1)
    with open(outp / "env_log_tool_agent.json", "w") as f:
        env = VerifiableEnv(eval_set)
        env.run(agents["tool_agent"])
        json.dump(env.log, f, indent=1)
    with open(outp / "report.json", "w") as f:
        json.dump(R, f, indent=1, default=str)
    from .report import write_markdown
    write_markdown(R, outp / "REPORT.md")
    log(f"[11] wrote {outp}/REPORT.md, report.json, eval_set.jsonl ({len(eval_set)} tasks)")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    run(a.seed, a.out)


if __name__ == "__main__":
    main()
