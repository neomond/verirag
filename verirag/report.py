"""Render report.json into a human-readable REPORT.md."""
from __future__ import annotations


def _table(rows: list[dict], cols: list[str], first: str = "") -> str:
    head = "| " + " | ".join([first] + cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    return head + "".join("| " + " | ".join([r["_name"]] + [str(r.get(c, "")) for c in cols]) + " |\n" for r in rows)


def write_markdown(R: dict, path) -> None:
    g, c, ct = R["generation"], R["coverage"], R["contamination"]
    L = ["# VeriRAG run report", "", f"Seed `{R['seed']}` · LLM backend `{g['llm_backend']}` · "
         f"paraphrase prompt `{g['prompt_version']}`", ""]

    L += ["## Headline numbers", ""]
    best = R["retrieval"]["ltr_hybrid"]
    L += [f"- **{g['train_tasks'] + g['eval_pool']} verifiable tasks** generated at **{g['accepted_tasks_per_sec']} tasks/s**; "
          f"curated eval set of **{c['greedy']['n_tasks']}** items.",
          f"- Coverage-optimal curation: **{c['greedy']['weighted_coverage']:.0%}** weighted taxonomy coverage vs "
          f"**{c['random']['weighted_coverage']:.0%}** for random selection at the same budget "
          f"({c['greedy']['cells_at_target']} vs {c['random']['cells_at_target']} of {c['greedy']['cells_total']} cells at target).",
          f"- Contamination detector on planted leaks: precision **{ct['precision']}**, recall **{ct['recall']}**; "
          f"{ct['removed']} training items removed before model training.",
          f"- Learned hybrid ranker: nDCG@10 **{best['ndcg@10']}** vs BM25 **{R['retrieval']['bm25']['ndcg@10']}**.",
          f"- Grader meta-tests: {R['graders']['rates']} over {R['graders']['n_checks']} checks; "
          f"QC fault-injection catch rate **{R['qc_fault_injection']['catch_rate']:.0%}**.",
          f"- Bias: counterfactual flip rate **{R['bias']['baseline_sklearn']['counterfactual_flip_rate']}** → "
          f"**{R['bias']['mitigation_cda']['counterfactual_flip_rate']}** with CDA "
          f"(balanced accuracy {R['bias']['baseline_sklearn']['balanced_accuracy']} → {R['bias']['mitigation_cda']['balanced_accuracy']}).",
          ""]

    L += ["## 1. Synthetic data factory", "", "| counter | eval | train |", "|---|---|---|"]
    for k in sorted(set(g["eval_counters"]) | set(g["train_counters"])):
        L.append(f"| {k} | {g['eval_counters'].get(k, 0)} | {g['train_counters'].get(k, 0)} |")
    if "simulated_llm_errors" in g:
        cm = {k: g["eval_counters"].get(f"verifier_{k}", 0) + g["train_counters"].get(f"verifier_{k}", 0)
              for k in ("tp", "fn", "fp", "tn")}
        rec = cm["tp"] / max(cm["tp"] + cm["fn"], 1)
        prec = cm["tp"] / max(cm["tp"] + cm["fp"], 1)
        L += ["", f"The offline LLM stand-in injected **{g['simulated_llm_errors']}** corruptions (changed numbers, "
              f"dropped entities/words). Paraphrase verifier vs. ground truth: TP={cm['tp']} FN={cm['fn']} FP={cm['fp']} "
              f"TN={cm['tn']} → recall **{rec:.1%}**, precision **{prec:.1%}**. Rejected rewrites are retried, then fall "
              "back to the verified template wording."]

    L += ["", "## 2. Taxonomy coverage", "",
          _table([{"_name": k, **{x: v for x, v in c[k].items() if x != "empty_cells"}} for k in ("pool", "greedy", "random")],
                 ["n_tasks", "cells_hit", "cells_at_target", "weighted_coverage", "normalised_entropy"]), ""]

    L += ["## 3. Contamination", "", "| metric | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in ct.items()]

    L += ["", "## 4. Retrieval (answerable eval items)", "",
          _table([{"_name": k, **v} for k, v in R["retrieval"].items()], ["recall@1", "recall@10", "mrr", "ndcg@10"]),
          "", f"LTR feature importance: `{R['training']['ltr_feature_importance']}`",
          "", f"Dense retriever InfoNCE loss by epoch: `{R['training']['dense_loss_by_epoch']}`", ""]

    L += ["## 5. Verifiable environment (end-to-end)", ""]
    L += [_table([{"_name": k, **v["overall"]} for k, v in R["env"].items()], ["n", "accuracy", "retrieval_recall"]), ""]
    skills = list(R["env"]["tool_agent"]["skill"])
    L += ["Accuracy by skill:", "", "| agent | " + " | ".join(skills) + " |", "|---|" + "---|" * len(skills)]
    for name, v in R["env"].items():
        L.append(f"| {name} | " + " | ".join(str(v["skill"].get(s, {}).get("accuracy", "")) for s in skills) + " |")
    for name in ("ltr_hybrid_reader", "tool_agent"):
        L += ["", f"Error types ({name}): `{R['env'][name]['error_types']}`"]
    L += [""]

    L += ["## 6. Quality controls", "", f"Grader meta-tests: `{R['graders']['rates']}`", "",
          f"QC fault injection: `{R['qc_fault_injection']}`", ""]

    L += ["## 7. Responsible AI — sentiment bias audit", "",
          _table([{"_name": k, **{x: v for x, v in R['bias'][k].items() if x != 'p_pos_by_region'}}
                  for k in ("baseline_sklearn", "torch_fasttext", "mitigation_entity_masking", "mitigation_cda")],
                 ["balanced_accuracy", "counterfactual_flip_rate", "max_p_pos_gap"]), "",
          f"Baseline P(positive) by region: `{R['bias']['baseline_sklearn']['p_pos_by_region']}`", "",
          f"Baseline top features: `{R['bias']['baseline_top_features']}`", "",
          f"PII scrub example: `{R['pii_scrub_example']}`", "", "### Risk register", "",
          "| risk | severity | detection | mitigation |", "|---|---|---|---|"]
    L += [f"| {r['risk']} | {r['severity']} | {r['detection']} | {r['mitigation']} |" for r in R["risk_register"]]
    L += ["", f"Stage timings (s): `{R['timings_sec']}`", ""]
    with open(path, "w") as f:
        f.write("\n".join(L))
