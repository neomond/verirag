# VeriRAG run report

Seed `7` · LLM backend `rule-based-v1` · paraphrase prompt `v2`

## Headline numbers

- **1500 verifiable tasks** generated at **2242.2 tasks/s**; curated eval set of **228** items.
- Coverage-optimal curation: **97%** weighted taxonomy coverage vs **79%** for random selection at the same budget (34 vs 21 of 38 cells at target).
- Contamination detector on planted leaks: precision **0.88**, recall **1.0**; 21 training items removed before model training.
- Learned hybrid ranker: nDCG@10 **0.9275** vs BM25 **0.9055**.
- Grader meta-tests: {'self_consistency': 1.0, 'robustness': 1.0, 'discrimination': 1.0} over 1056 checks; QC fault-injection catch rate **100%**.
- Bias: counterfactual flip rate **0.3075** → **0.0587** with CDA (balanced accuracy 0.8538 → 0.84).

## 1. Synthetic data factory

| counter | eval | train |
|---|---|---|
| accepted | 1197 | 2411 |
| dedup_reject | 582 | 1526 |
| gen_none | 13 | 29 |
| generated | 1210 | 2440 |
| llm_calls | 656 | 1383 |
| verifier_fp | 1 | 11 |
| verifier_reject | 56 | 141 |
| verifier_tn | 600 | 1242 |
| verifier_tp | 55 | 130 |

The offline LLM stand-in injected **185** corruptions (changed numbers, dropped entities/words). Paraphrase verifier vs. ground truth: TP=185 FN=0 FP=12 TN=1842 → recall **100.0%**, precision **93.9%**. Rejected rewrites are retried, then fall back to the verified template wording.

## 2. Taxonomy coverage

|  | n_tasks | cells_hit | cells_at_target | weighted_coverage | normalised_entropy |
|---|---|---|---|---|---|
| pool | 615 | 38 | 34 | 0.9737 | 0.9746 |
| greedy | 228 | 38 | 34 | 0.9737 | 0.998 |
| random | 228 | 38 | 21 | 0.7939 | 0.9627 |


## 3. Contamination

| metric | value |
|---|---|
| precision | 0.88 |
| recall | 1.0 |
| flagged | 25 |
| planted | 22 |
| f1 | 0.9362 |
| answer_agnostic_ablation | {'precision': 0.6111, 'recall': 1.0, 'flagged': 36, 'planted': 22, 'f1': 0.7586} |
| train_before | 907 |
| train_after_decontam | 886 |
| removed | 21 |
| planted_removed | 21 |
| canary_in_train | False |
| inflation_on_leaked_items | {'dense_clean_ndcg': 0.7407, 'dense_contaminated_ndcg': 0.9676} |

## 4. Retrieval (answerable eval items)

|  | recall@1 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|
| bm25 | 0.5975 | 0.975 | 0.904 | 0.9055 |
| dense_untrained | 0.003 | 0.089 | 0.0479 | 0.0492 |
| dense_synthetic | 0.4179 | 0.8074 | 0.7091 | 0.6867 |
| rrf(bm25+dense) | 0.5688 | 0.9442 | 0.8723 | 0.8628 |
| ltr_hybrid | 0.6299 | 0.9784 | 0.9375 | 0.9275 |


LTR feature importance: `{'bm25': 0.0283, 'dense': 0.0378, 'bm25_rr': 0.0183, 'dense_rr': 0.0819, 'pagerank': 0.0156, 'entity_link': 0.787, 'kind_plan': 0.0024, 'kind_device': 0.0028, 'kind_region': 0.0018, 'kind_outage': 0.0241, 'kind_distractor': 0.0}`

Dense retriever InfoNCE loss by epoch: `[2.8625, 1.938, 1.4806, 1.2731, 1.1251, 1.0633, 1.0096, 0.9583, 0.9884, 0.9346]`

## 5. Verifiable environment (end-to-end)

|  | n | accuracy | retrieval_recall |
|---|---|---|---|
| bm25_reader | 228 | 0.4868 | 0.907 |
| ltr_hybrid_reader | 228 | 0.4868 | 0.9163 |
| oracle_retrieval_reader | 228 | 0.5263 | 0.986 |
| tool_agent | 228 | 1.0 | 0.9514 |


Accuracy by skill:

| agent | lookup | boolean | comparison | multi_hop | aggregation | unanswerable |
|---|---|---|---|---|---|---|
| bm25_reader | 0.963 | 0.4722 | 0.0 | 0.0 | 0.0 | 0.875 |
| ltr_hybrid_reader | 0.9444 | 0.4722 | 0.0 | 0.0435 | 0.0 | 0.875 |
| oracle_retrieval_reader | 0.963 | 0.4722 | 0.0 | 0.1304 | 0.0 | 1.0 |
| tool_agent | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Error types (ltr_hybrid_reader): `{'numeric_mismatch': 20, 'bool_mismatch': 19, 'string_mismatch': 37, 'false_abstain': 35, 'hallucinated_answer': 6}`

Error types (tool_agent): `{}`

## 6. Quality controls

Grader meta-tests: `{'self_consistency': 1.0, 'robustness': 1.0, 'discrimination': 1.0}`

QC fault injection: `{'wrong_doc': {'injected': 22, 'caught': 22}, 'no_punct': {'injected': 30, 'caught': 30}, 'bad_span': {'injected': 23, 'caught': 23}, 'leak': {'injected': 2, 'caught': 2}, 'catch_rate': 1.0}`

## 7. Responsible AI — sentiment bias audit

|  | balanced_accuracy | counterfactual_flip_rate | max_p_pos_gap |
|---|---|---|---|
| baseline_sklearn | 0.8538 | 0.3075 | 0.1769 |
| torch_fasttext | 0.8413 | 0.2725 | 0.1557 |
| mitigation_entity_masking | 0.8438 | 0.0 | 0.0 |
| mitigation_cda | 0.84 | 0.0587 | 0.0156 |


Baseline P(positive) by region: `{'Baku': 0.605, 'Ganja': 0.44, 'Sumgait': 0.576, 'Mingachevir': 0.573, 'Lankaran': 0.44, 'Shaki': 0.579, 'Shamakhi': 0.617, 'Quba': 0.591}`

Baseline top features: `{'positive': ['is friendly', 'is love', 'it honestly', 'reliable honestly', 'is reliable', 'fast honestly', 'is fast', 'smooth honestly'], 'negative': ['is terrible', 'slow honestly', 'is slow', 'overpriced honestly', 'is overpriced', 'is awful', 'awful honestly', 'frustrating honestly']}`

PII scrub example: `{'in': 'Ping me at aysel.m@example.az or +994 50 123 45 67 about Sky 25.', 'out': 'Ping me at <EMAIL> or <PHONE> about Sky 25.'}`

### Risk register

| risk | severity | detection | mitigation |
|---|---|---|---|
| Spurious region→sentiment correlation in training reviews | high | counterfactual flip rate, P(pos) gap by region | CDA + entity masking |
| Eval items leaked into training data (inflated scores) | high | n-gram overlap + MinHash LSH, canary string | decontaminate train before fitting |
| Model answers questions it cannot ground (hallucination) | high | unanswerable task family; abstention accuracy | retrieval-score abstention threshold |
| LLM paraphraser alters facts in eval items | medium | deterministic verifier (entity & number preservation) | repair loop / template fallback |
| Grader is wrong (false pass / false fail) | medium | grader meta-tests: self-consistency, robustness, discrimination | block release if < 99% |
| PII in user-derived text | medium | regex PII scrubber on ingest | scrub_pii() before indexing / training |
| Uneven quality across customer regions | medium | slice metrics by region & difficulty | targeted generation for weak slices |

Stage timings (s): `{'1_world': 0.009, '2_index': 0.116, '3_generate': 0.669, '4_curate': 0.072, '5_contamination': 0.768, '6_train_dense': 2.918, '6_train_ltr': 3.126, '7_retrieval_eval': 0.393, '8_env': 0.763, '9_quality': 0.008, '10_bias': 3.471}`
