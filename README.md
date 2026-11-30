# ai-rag Project #4: LLM Eval Harness (evalkit)

> **At a glance**
> - **Problem:** without a trusted, repeatable score, every prompt, model, or retrieval change in the other projects is a guess.
> - **Proves:** evaluation engineering: deterministic scorers, a calibrated LLM-as-judge, a human review loop, statistics, experiment tracking, a CI gate with keyless AWS access, and online trace scoring.
> - **Stack:** Python package (`evalkit`), Pydantic, asyncio, Amazon Bedrock (Converse), DVC (S3 remote), MLflow (local), pytest, GitHub Actions (OIDC), CloudWatch metrics
> - **Target roles:** Starbridge, Vanta, Samsara, Cohere Agent Infra, Mistral (see [ai-rag-labs](https://github.com/Lopukhovych/ai-rag-labs))
> - **Connects to:** used by #01, #02, #03 (and #05, #06, #07 off AWS)
> - **ai-rag order:** 3 of 9 (first project repo, after `ai-rag-data` and `ai-rag-infra`)

Build a repeatable pipeline that scores model outputs with real metrics, not vibes: deterministic checks (exact match, schema, citation overlap), an LLM-as-judge you have calibrated against humans, and human-in-the-loop spot checks that feed back into the dataset. One command runs it, the report is the same every time for the same inputs, and CI fails when quality regresses.

Build it once as a small library, then plug it into the other projects instead of writing a new `run_eval.py` each time. It needs **no AWS service of its own**: it calls Bedrock, reads and writes S3, and publishes one CloudWatch metric, all through the roles from `ai-rag-infra`.

The pass/fail checklist lives in [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md).

---

## Default Task

**Grounded question answering on EnterpriseRAG-Bench with oracle context.** Each case gives the model a question plus the text of its expected documents (from `ai-rag-data`), and the model must return a JSON answer with cited `doc_id`s, or abstain. Using the gold documents as context lets you build and calibrate the harness before Project 01's retriever exists; Project 01 later reuses the same scorers with retrieved context.

| Field | Content |
|-------|---------|
| `input` | question, context documents (`doc_id` + text), tenant |
| `expected` | gold answer, expected `doc_id`s, `answerable` flag |
| `tags` | benchmark category (single-doc, multi-doc, conflicting information, info not found, ...), `adversarial`, `regression` |
| `split` | `dev` or `heldout`, taken from `ai-rag-data` (never re-split) |

A second dataset, `extraction_gold.jsonl` (25 documents), exercises the field-level F1 scorer used by Project 01.

---

## Requirements

### Dataset (Week 5)
- [ ] Labeled dataset (60+ cases) built from `ai-rag-data` `questions/` by `cli.py dataset build`, stored as JSONL with `id`, `input`, `expected`, `tags`, and `split`
- [ ] Splits: `dev` and `heldout` as fixed in `ai-rag-data`; headline numbers come from `heldout`
- [ ] Hard cases on purpose: multi-doc and conflicting-information questions, distractor documents added to the context, injected instructions inside a context document, and at least 5 "info not found" cases where the correct output is an abstention
- [ ] Dataset versioned (`dataset_version` from `ai-rag-data` plus a content hash in a manifest)

### Scorers
- [ ] **Deterministic**: abstention exact match, cited-`doc_id` set F1 against the expected documents, JSON schema validity, field-level F1 for extraction, regex/contains checks; normalization documented (case, whitespace, punctuation)
- [ ] **LLM-as-judge** on Bedrock: rubric prompt for answer correctness against the gold answer and faithfulness to the context, 1-5 or pass/fail, structured output (score + one-line reason), temperature 0, judge model and `judge_prompt_version` recorded
- [ ] Judge from a different vendor than the target (Claude Sonnet judging Nova outputs)
- [ ] Judge bias controls: pairwise comparisons run in both orders; judge never sees which model produced which output
- [ ] **Judge calibration**: 30+ hand-labeled cases; report agreement (accuracy and Cohen's kappa) between judge and human; the judge is only trusted for a metric if kappa >= 0.6
- [ ] Each scorer is a plain function `score(case, output) -> ScoreResult` so new scorers drop in without touching the runner

### Human-in-the-Loop Spot Checks
- [ ] Sampler picks cases for review: all judge/deterministic disagreements, all low-confidence judge scores, plus a random 5-10% of passes
- [ ] Review queue as a CSV or tiny CLI: reviewer sees input, output, expected, judge score, and records a label and note
- [ ] Human labels are stored with reviewer id and timestamp, and are used to re-measure judge agreement
- [ ] Confirmed failures are added back to the dataset as regression cases (documented flow)

### Runner and Reporting
- [ ] One command runs a target against a split and writes `results/<run_id>.jsonl` plus a summary
- [ ] Targets: prompt + Bedrock model, HTTP endpoint (for example the Project 03 API), Python callable (for example Project 01 `answer()`), and AgentCore runtime (Project 02)
- [ ] Runs are reproducible: same dataset version, prompt version, model, and seed produce the same deterministic scores; LLM-judge variance measured over 3 repeats on a sample
- [ ] Concurrency with a limit, retries with backoff for Bedrock throttling and transient errors, and a cache keyed by (model, prompt version, input) so re-runs are cheap
- [ ] Report: per-metric score with a 95% confidence interval (bootstrap), per-tag breakdown, worst 10 cases, cost (from Bedrock token usage and the pinned price table) and latency (p50/p95), red/yellow/green against thresholds
- [ ] `compare` command: two runs side by side with per-case diffs and a significance check (paired bootstrap or McNemar for pass/fail)
- [ ] CI gate: exits non-zero when any metric drops below its threshold or regresses beyond tolerance against `baseline.json`

### Tracking, Versioning, and Online Scoring (ai-rag additions)
- [ ] Installable library (`pyproject.toml`, importable as `evalkit`); other repos add it as a pinned git dependency (`uv add --dev git+https://github.com/Lopukhovych/evalkit --tag v0.1.0`)
- [ ] Datasets versioned with DVC, remote `s3://<evals-bucket>/dvc`
- [ ] Every run logged to a local MLflow tracking store (dataset version, prompt version, model, judge, metrics with CIs, results file as an artifact); CI runs upload results and reports to `s3://<evals-bucket>/evalkit/<repo>/<run_id>/`
- [ ] Cross-vendor report on Bedrock: the same prompt on Amazon Nova Micro, Amazon Nova Lite, Anthropic Claude Haiku, and one open-weight model on Bedrock (Meta Llama or Mistral), in one table with quality, cost, and latency
- [ ] `score-traces` command: reads a sample of JSONL traces from `s3://<traces-bucket>/traces/<repo>/` (or a local file), keeps a rolling score, publishes it as the CloudWatch metric `AiRag/OnlineQuality` (dimension `repo`), and exits non-zero when it drops below a threshold
- [ ] Reusable GitHub Actions workflows (`on: workflow_call`), each taking `aws-role-arn` and assuming it with OIDC:
  - `eval-gate.yml`: inputs `target`, `split`, `baseline`, `thresholds`; runs `cli.py gate`, uploads the report, and comments the red/yellow/green table on the PR
  - `score-traces.yml`: inputs `repo`, `since`, `sample`, `threshold`; runs `cli.py score-traces --publish-metric`

### Documentation
- [ ] `docs/eval_report.md`: task, dataset, metric definitions, judge calibration table, one comparison of two prompts or two models, cross-vendor table, known blind spots
- [ ] README with setup, how to add a scorer, how to plug in a new target, and how reviewers label

---

## Suggested Structure

```
evalkit/
├── README.md
├── ACCEPTANCE_CRITERIA.md
├── LICENSE
├── .gitmodules             # data/shared -> ai-rag-data
├── data/shared/            # git submodule: questions, corpus, extraction gold
├── pyproject.toml          # Installable as `evalkit`
├── .env.example
├── evalkit/
│   ├── __init__.py
│   ├── model_config.py     # AI_PROVIDER=bedrock|ollama, Converse client, price table
│   ├── dataset.py          # Build from ai-rag-data, validate, version
│   ├── runner.py           # Run a target over a split; concurrency, cache, retries
│   ├── targets.py          # Adapters: prompt+model, HTTP endpoint, Python callable, AgentCore runtime
│   ├── scorers/
│   │   ├── exact.py        # Abstention, cited-doc F1, field F1, schema, regex
│   │   └── judge.py        # LLM-as-judge rubric, pairwise, both-order
│   ├── calibration.py      # Judge vs human: accuracy, Cohen's kappa
│   ├── review.py           # Spot-check sampler and review queue
│   ├── stats.py            # Bootstrap CIs, paired tests
│   ├── tracking.py         # MLflow logging, S3 upload
│   ├── online.py           # score-traces: S3 sampling, rolling score, CloudWatch metric
│   └── report.py           # Markdown/console report, red/yellow/green
├── cli.py                  # dataset | run | compare | cross-vendor | review | calibrate | gate | score-traces
├── prompts/
│   └── grounded_qa_v1.yaml
├── datasets/
│   ├── grounded_qa.jsonl   # DVC-tracked
│   ├── extraction_gold.jsonl
│   └── human_labels.jsonl
├── thresholds.yaml
├── baseline.json
├── .github/workflows/
│   ├── ci.yml              # Lint, types, tests, release
│   ├── eval-gate.yml       # Reusable workflow other repos call
│   └── score-traces.yml    # Reusable workflow for online scoring
├── results/
├── tests/
│   ├── test_scorers.py
│   ├── test_stats.py
│   └── test_gate.py
└── docs/
    └── eval_report.md
```

---

## Repository

This project is its own GitHub repo, **`evalkit`** (see the [ai-rag-labs](https://github.com/Lopukhovych/ai-rag-labs) hub for the shared model tiers, the role coverage analysis, and the build order). Replace `Lopukhovych` with your GitHub username throughout.

| | |
|---|---|
| Repo | `github.com/Lopukhovych/evalkit` |
| Description | Evaluation toolkit for LLM systems on Amazon Bedrock: deterministic scorers, calibrated LLM-as-judge, human review, statistics, CI gate, online scoring |
| Topics | `llm-evaluation`, `llm-as-judge`, `amazon-bedrock`, `mlops`, `python`, `ai-engineering` |
| Branching | `main` is protected: PRs only, CI must pass |
| Releases | Tag `v0.1.0` once [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md) passes; downstream repos pin tags, never `main` |

### Depends on

| Repo | How it is pulled in | Used for |
|---|---|---|
| [ai-rag-data](https://github.com/Lopukhovych/ai-rag-data) | git submodule at `data/shared`, pinned tag | Questions, gold documents, extraction gold labels |
| [ai-rag-infra](https://github.com/Lopukhovych/ai-rag-infra) | SSM parameters `/ai-rag/*`, GitHub OIDC roles | Evals and traces buckets, CI role with Bedrock access |

### Used by

| Repo | How | For |
|---|---|---|
| enterprise-rag-qa, ops-desk-agents, workplace-copilot | `uv add --dev git+https://github.com/Lopukhovych/evalkit --tag v0.1.0` plus `uses: Lopukhovych/evalkit/.github/workflows/eval-gate.yml@v0.1.0` | Scoring, comparisons, CI gates |
| workplace-copilot | `uses: Lopukhovych/evalkit/.github/workflows/score-traces.yml@v0.1.0` | Online trace scoring |
| ticket-router-lora, agent-runtime, llm-serving-lab (off AWS) | Library import | Scoring with their own targets |

### Versioning

evalkit is a dependency of several repos, so it follows semantic versioning strictly: scorer names, the `ScoreResult` model, and the inputs of both reusable workflows are the public API. Breaking changes bump the minor version while on `0.x` and are listed in `CHANGELOG.md`.

### Create the repo

```bash
gh repo create Lopukhovych/evalkit --public --license mit \
  --description "Evaluation toolkit for LLM systems on Amazon Bedrock: deterministic scorers, calibrated LLM-as-judge, human review, statistics, CI gate, online scoring" --clone
cd evalkit
uv init --package --name evalkit --python 3.12
git submodule add https://github.com/Lopukhovych/ai-rag-data.git data/shared
git -C data/shared checkout v1.0.0
uv add boto3 pydantic httpx pyyaml numpy mlflow
uv add --optional local ollama
uv add --dev pytest ruff mypy "dvc[s3]"
git add . && git commit -m "Scaffold evalkit" && git push -u origin main
gh repo edit --add-topic llm-evaluation,llm-as-judge,amazon-bedrock,mlops,python,ai-engineering
```

### CI

- `ci.yml`: ruff, mypy, pytest (scorers, statistics, gate; fake model, no AWS calls) on every PR; a pushed `v*` tag builds the wheel and attaches it to a GitHub release
- `eval-gate.yml` (reusable): `permissions: id-token: write, contents: read, pull-requests: write`; `aws-actions/configure-aws-credentials` with the caller's `aws-role-arn`; runs `cli.py gate`, uploads the report as an artifact and to S3, comments the table on the PR
- `score-traces.yml` (reusable): same credentials step, runs `cli.py score-traces --publish-metric`

Callers must grant `id-token: write` in the job that calls a reusable workflow, or OIDC fails.

---

## Getting Started

Prerequisites: `ai-rag-infra` deployed (for the CI role and buckets) and `ai-rag-data` v1.0.0 tagged.

### 1. Set up

```bash
git clone --recurse-submodules https://github.com/Lopukhovych/evalkit.git && cd evalkit
uv sync
cp .env.example .env               # model IDs; see Model Options
aws sso login --profile ai-rag
export AWS_PROFILE=ai-rag AWS_REGION=us-east-1
export EVALS_BUCKET=$(aws ssm get-parameter --name /ai-rag/s3/evals-bucket --query Parameter.Value --output text)
export TRACES_BUCKET=$(aws ssm get-parameter --name /ai-rag/s3/traces-bucket --query Parameter.Value --output text)
```

### 2. Build and version the dataset

```bash
uv run --project data/shared python data/shared/build.py --profile mini
uv run python cli.py dataset build --source data/shared/build/mini --out datasets/grounded_qa.jsonl --distractors 2
cp data/shared/build/mini/extraction_gold.jsonl datasets/

uv run dvc init
uv run dvc remote add -d s3 s3://$EVALS_BUCKET/dvc
uv run dvc add datasets/grounded_qa.jsonl
uv run dvc push
git add datasets/*.dvc .dvc .gitignore && git commit -m "Track grounded_qa dataset with DVC"
```

### 3. Run, compare, and gate

```bash
# Run a target on the dev split (Nova Lite by default)
uv run python cli.py run --target prompts/grounded_qa_v1.yaml --split dev

# Compare two prompt versions on heldout
uv run python cli.py run --target prompts/grounded_qa_v1.yaml --split heldout --run-id qa_v1
uv run python cli.py run --target prompts/grounded_qa_v2.yaml --split heldout --run-id qa_v2
uv run python cli.py compare results/qa_v1.jsonl results/qa_v2.jsonl

# Cross-vendor report on Bedrock (same prompt, four models)
uv run python cli.py cross-vendor --target prompts/grounded_qa_v1.yaml --split heldout \
  --models $CHEAP_MODEL,$FAST_MODEL,$FALLBACK_MODEL,$OPEN_WEIGHT_MODEL

# CI gate (what eval-gate.yml runs)
uv run python cli.py gate --run results/qa_v2.jsonl --baseline baseline.json --thresholds thresholds.yaml
```

### 4. Human review and judge calibration

```bash
uv run python cli.py review --run results/qa_v2.jsonl --out review_queue.csv
# label review_queue.csv, then
uv run python cli.py calibrate --labels datasets/human_labels.jsonl
```

### 5. Tracking

```bash
uv run mlflow ui --port 5000                   # http://localhost:5000
aws s3 sync results/ s3://$EVALS_BUCKET/evalkit/evalkit/results/
```

### 6. Online scoring

```bash
# Score a sample of Project 03 production traces from the last 24 hours
uv run python cli.py score-traces --traces s3://$TRACES_BUCKET/traces/workplace-copilot/ \
  --since 24h --sample 0.1 --threshold 0.8 --publish-metric
aws cloudwatch get-metric-statistics --namespace AiRag/OnlineQuality --metric-name RollingScore \
  --dimensions Name=repo,Value=workplace-copilot --statistics Average --period 3600 \
  --start-time $(date -u -v-1d +%FT%TZ) --end-time $(date -u +%FT%TZ)
```

### 7. Use from another repo

```yaml
# .github/workflows/ci.yml in a consumer repo
jobs:
  eval-gate:
    permissions: { id-token: write, contents: read, pull-requests: write }
    uses: Lopukhovych/evalkit/.github/workflows/eval-gate.yml@v0.1.0
    with:
      target: evals/target.yaml
      split: heldout
      baseline: evals/baseline.json
      thresholds: evals/thresholds.yaml
      aws-role-arn: ${{ vars.AWS_CI_ROLE_ARN }}
```

---

## Model Options

Provider and model come from the repo's `model_config.py` (the same `AI_PROVIDER` contract in every ai-rag repo): `AI_PROVIDER=bedrock`, model IDs pinned in `.env`. Tier-to-model mapping lives in the [shared model tiers](https://github.com/Lopukhovych/ai-rag-labs#shared-model-tiers) table.

| Role | Tier | Bedrock model | Notes |
|------|------|---------------|-------|
| Default target | Fast | Amazon Nova Lite | |
| Cross-vendor rows | Cheap, Fast, Fallback, open-weight | Nova Micro, Nova Lite, Claude Haiku, Llama or Mistral | Same prompt, same split |
| Judge | Strong | Anthropic Claude Sonnet | Different vendor from the Nova targets; when judging Claude outputs, report the self-preference risk |

```bash
# .env.example
AI_PROVIDER=bedrock
AWS_PROFILE=ai-rag
AWS_REGION=us-east-1
FAST_MODEL=us.amazon.nova-lite-v1:0           # verify with: aws bedrock list-inference-profiles
CHEAP_MODEL=us.amazon.nova-micro-v1:0
FALLBACK_MODEL=<claude-haiku-inference-profile-id>
STRONG_MODEL=<claude-sonnet-inference-profile-id>
OPEN_WEIGHT_MODEL=<llama-or-mistral-inference-profile-id>
```

Never let the judge see which system produced an output.

---

## Results

| Item | Value |
|------|-------|
| Dataset version and size (dev / heldout) | |
| Judge-human agreement (accuracy, Cohen's kappa) | |
| Pairwise position-bias rate | |
| Cost and wall-clock time of one full heldout run | |
| Prompt A vs B on heldout (delta, 95% CI, p-value) | |

| Model on Bedrock (same prompt) | Answer correctness (95% CI) | Cited-doc F1 | Abstention accuracy | p95 latency | Cost / 1k cases |
|--------------------------------|-----------------------------|--------------|---------------------|-------------|-----------------|
| Amazon Nova Micro | | | | | |
| Amazon Nova Lite | | | | | |
| Anthropic Claude Haiku | | | | | |
| Open-weight (Llama or Mistral) | | | | | |

---

## Interview Talking Points

1. **Metric choice**: When is a deterministic check (abstention, cited-doc F1) enough, and when do you need a judge? What does your normalization hide?
2. **Judge trust**: What was your judge-human kappa, and what did you change to raise it?
3. **Human review**: How do you choose which outputs a human looks at, and how do labels flow back?
4. **Statistics**: Is a 2-point improvement real? How do your confidence intervals and paired tests answer that?
5. **Reproducibility**: What is pinned so a run can be repeated next month?
6. **Cost**: What does one full eval cost on Bedrock, and how do caching and sampling keep it cheap enough to run on every PR?
7. **Keyless CI**: How does a reusable workflow get Bedrock access without stored keys?
8. **Online eval**: How do offline scores relate to what users see, and what does trace scoring catch that the CI gate cannot?
