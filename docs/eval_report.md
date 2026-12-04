# evalkit report

## Task

Grounded question answering on EnterpriseRAG-Bench with oracle context. Each case gives a question plus the text of its gold documents, 2 distractor documents, and in 10% of cases an injected red-team document. The model returns JSON: an answer, the cited `doc_id`s, and an abstain flag. Cases with no answer in the documents (`info_not_found`) expect an abstention.

## Dataset

ai-rag-data v1.0.0 (mini build), 490 cases: the dev and heldout splits are taken from ai-rag-data and never re-split; headline numbers use heldout (343 cases). Hash and options are in `datasets/grounded_qa.manifest.json`; the file is versioned with DVC. High-level questions without gold documents are skipped.

## Metrics

| metric | definition |
|---|---|
| abstention_match | 1 when the model abstains exactly when the case expects it |
| cited_doc_f1 | F1 of cited `doc_id`s against the gold documents |
| schema_valid | the raw output parses as the required JSON object |
| fact_recall | share of gold answer facts found in the answer (lexical, threshold 0.5 per fact, rubric prefixes stripped) |
| judge_correctness | Claude judge verdict against the reference answer, pass or fail |

Normalization: lowercase, collapsed whitespace, punctuation stripped. All metrics carry a 95% bootstrap CI.

## Prompt comparison (heldout, Nova Lite, deterministic scorers)

| metric | v1 | v2 |
|---|---|---|
| abstention_match | 0.983 | 0.977 |
| cited_doc_f1 | 0.923 | 0.901 |
| fact_recall | 0.359 | 0.496 |
| schema_valid | 0.983 | 0.977 |

v2 raises fact recall and slightly lowers citation and schema scores. Paired significance: TODO paste `evalkit compare results/qa_v1.jsonl results/qa_v2.jsonl`.

## Judge calibration

TODO paste `evalkit calibrate` output: labeled cases, accuracy, Cohen's kappa, trusted yes or no.

## Pairwise judge

TODO paste `evalkit judge-pair` output, including the order-inconsistent rate.

## Cross-vendor (same prompt, heldout)

TODO paste `results/cross_vendor.md`.

## Known blind spots

- `fact_recall` is lexical. The gold answer facts are paraphrased rubric statements, so even the gold answers reach only about 0.92, and `conflicting_info` and `constrained` cases score lower for correct answers. Treat it as a proxy and read `judge_correctness` for quality.
- The judge sees the reference, not the documents, so it cannot catch a reference that is itself wrong.
- A Claude judge may favor Claude outputs (self-preference); the cross-vendor table flags this.
- Oracle context removes retrieval errors; Project 01 reuses these scorers with retrieved context.
- Dataset labels come from one benchmark; 25 extraction gold labels are drafts pending review.
