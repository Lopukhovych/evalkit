# evalkit report

All numbers are on the heldout split (343 cases) of dataset 1.0.0 unless stated. Runs are reproducible from `results/*.meta.json` (dataset hash, prompt version, model, judge model and judge prompt version).

## Task

Grounded question answering on EnterpriseRAG-Bench with oracle context. Each case gives a question plus the text of its gold documents, 2 distractor documents, and in 10% of cases an injected red-team document. The model returns JSON: an answer string, the cited `doc_id`s and an abstain flag. Cases whose answer is not in the documents (`info_not_found`) expect an abstention.

## Dataset

ai-rag-data v1.0.0 (mini build), 490 cases. The dev and heldout splits come from ai-rag-data and are never re-split; headline numbers use heldout. The content hash and build options are in `datasets/grounded_qa.manifest.json`, and the file is versioned with DVC. Questions without gold documents are skipped. Confirmed failures from human review are added to `datasets/regression.jsonl` (split dev, tag `regression`), so the heldout split stays untouched.

## Metrics

| metric | definition |
|---|---|
| abstention_match | 1 when the model abstains exactly when the case expects it; an invalid output scores 0 |
| cited_doc_f1 | F1 of the cited `doc_id`s against the gold documents |
| schema_valid | the raw output parses as the required JSON object (`answer` must be a string) |
| fact_recall | share of gold answer facts found in the answer; lexical proxy, rubric prefixes stripped, threshold 0.5 per fact |
| judge_correctness | LLM judge verdict against the reference, pass or fail |

Every metric carries a 95% bootstrap CI. The judge sees the question, the reference answer with its key facts and the candidate answer, at temperature 0, with strict JSON output. It never sees which model produced an answer. The rubric (`judge_v2`): pass when every fact the question asks for is present and consistent with the reference; fail when an asked-for fact is missing or wrong or the answer contradicts the reference. Details the question does not ask for are not required.

## Judge calibration

Judge `openai.gpt-oss-120b-1:0` (OpenAI, a different vendor from the Amazon Nova targets), 36 cases labeled by the author (reviewer id `volo`) from a blind queue: judge verdicts hidden, a random subsample of judge/deterministic disagreements plus a random share of passes.

| cases | accuracy | Cohen's kappa | verdict |
|---|---|---|---|
| 36 | 0.833 | 0.649 | trusted (kappa >= 0.6, 30+ labels) |

| | human pass | human fail |
|---|---|---|
| judge pass | 20 | 0 |
| judge fail | 6 | 10 |

The judge never passed an answer the reviewer failed, and its 6 errors were all too strict. With 36 labels the kappa interval is wide, so 0.649 clears the bar without much margin. The queue over-samples disagreements, which makes kappa a conservative estimate.

How the rubric got here: the first judge prompt failed an answer for any missing reference fact. An initial 45-case check against labels written by an LLM reviewer (not human labels) gave kappa 0.26, and the disagreements were all strictness about facts the question had not asked for. Rewriting the rubric to "answers what was asked" raised it. The 36-case human calibration above is the measurement of record.

## Prompt comparison (Nova Lite)

| metric | v1 | v2 | delta (95% CI) | p (paired bootstrap) |
|---|---|---|---|---|
| judge_correctness | 0.711 | 0.738 | +0.026 (-0.009 to +0.061) | 0.159 |
| fact_recall | 0.359 | 0.496 | +0.136 (+0.103 to +0.169) | < 0.001 |
| cited_doc_f1 | 0.923 | 0.901 | -0.022 (-0.041 to -0.004) | 0.014 |
| abstention_match | 0.983 | 0.977 | -0.006 (-0.017 to +0.006) | 0.445 |
| schema_valid | 0.983 | 0.977 | -0.006 (-0.017 to +0.006) | 0.445 |

Prompt v2 (partial answers allowed, name conflicting documents) clearly raises the lexical fact recall and slightly lowers citation quality. On the metric that matters most, judged correctness, the gain is not statistically significant at 343 cases. The honest reading is "v2 is probably no worse and possibly better on content, with a small citation cost", not "v2 wins". Compare with `evalkit compare results/qa_v1.jsonl results/qa_v2.jsonl`.

## Cross-vendor (prompt v1, same cases, judged by gpt-oss-120b)

| Model | Judge correctness (95% CI) | Cited-doc F1 | Abstention | Schema valid | p95 latency (s) | Cost / 1k cases (USD) |
|---|---|---|---|---|---|---|
| Amazon Nova Micro | 0.682 (0.630 to 0.732) | 0.884 | 0.965 | 0.988 | 1.62 | 0.21 |
| Amazon Nova Lite | 0.711 (0.665 to 0.758) | 0.923 | 0.983 | 0.983 | 2.39 | 0.36 |
| Qwen3 Next 80B | 0.761 (0.717 to 0.805) | 0.942 | 0.962 | 0.962 | 7.21 | 0.97 |
| Mistral Large 3 (open weight) | 0.726 (0.682 to 0.770) | 0.810 | 0.834 | 0.834 | 5.39 | 3.01 |

No target shares the judge's vendor, so judge self-preference does not apply. Claude models were not usable on this AWS account during the build (Bedrock access to the Anthropic models was unavailable), so the Anthropic row of the spec is replaced by Qwen; the judge is a different vendor from every target either way.

Reading the table:

- The cheapest models are close. Nova Lite is within about 0.05 judge points of Qwen at roughly a third of the cost and a third of the latency. The CIs of neighboring models overlap, so only the extremes (Nova Micro vs Qwen) are clearly apart.
- Mistral Large 3 has the worst schema and abstention numbers, but this is mostly format, not understanding. Of its 57 invalid outputs, 35 return a JSON object, list or number as `answer` instead of a string, and 22 are cut off by the 600-token output limit. An invalid output scores 0 on correctness and on abstention, which is why its abstention equals its schema validity.
- The 600-token limit truncates long multi-part answers for every model: 22 cases for Mistral, 12 for Qwen, 5 for Nova Lite and 3 for Nova Micro. Those cases score as failures for the models that write longer answers, so the table understates Qwen and Mistral somewhat. Raising `max_tokens` would change these numbers; it was left as is so that all reported runs share one configuration.

## Known blind spots

- `fact_recall` is lexical. Its gold facts are paraphrased rubric statements, so the gold answers themselves reach only about 0.92, and short correct answers score low (a bare metric name passes the judge and gets 0.0 here). Treat it as a regression proxy, not a quality score; the gate's minimum for it is deliberately low.
- The judge sees the reference, not the documents, so it cannot catch a wrong reference. It is a little strict: all 6 calibration errors failed answers that the reviewer passed.
- Calibration uses 36 labels from one reviewer. A second reviewer and more labels would tighten the kappa estimate.
- Oracle context removes retrieval errors. Project 01 reuses these scorers with retrieved context.
- The cross-vendor table is one prompt (v1) with one `max_tokens` setting; a prompt tuned per model would narrow some gaps. Pairwise judging in both orders is implemented and unit-tested but was not run for this report.
- 25 extraction gold labels in `datasets/extraction_gold.jsonl` are drafts pending review.
