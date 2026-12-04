# evalkit

A small, installable evaluation harness for grounded question answering. It scores model outputs with deterministic checks and a calibrated LLM judge, routes disputed cases to a human reviewer, reports every metric with a bootstrap confidence interval, and fails CI when quality drops.

- **Deterministic scorers:** abstention match, cited-document F1, JSON schema validity, lexical fact recall, field-level F1 for extraction.
- **LLM judge (Amazon Bedrock):** a judge from a different vendor than the target (gpt-oss-120b judging Nova, Qwen and Mistral outputs) at temperature 0 with a strict JSON verdict; pairwise comparison runs in both orders. The judge is trusted only after calibration against human labels (kappa >= 0.6 on 30+ labels; measured 0.65 on 36).
- **Human review loop:** CSV queue of disagreements, low-confidence verdicts and a random sample of passes; labels carry reviewer and timestamp; confirmed failures become regression cases.
- **Statistics:** bootstrap CIs, paired bootstrap and exact McNemar for run comparison.
- **Gate:** exits non-zero when a metric falls below its threshold or regresses beyond tolerance against `baseline.json`.
- **Tracking and online scoring:** MLflow (SQLite), S3 upload, DVC-versioned dataset, `score-traces` publishes a rolling score to CloudWatch (`AiRag/OnlineQuality`).
- **Reusable workflows:** `eval-gate.yml` and `score-traces.yml`, keyless through GitHub OIDC.

Results and known blind spots: [docs/eval_report.md](docs/eval_report.md).

## Setup

```bash
git clone --recurse-submodules https://github.com/Lopukhovych/evalkit && cd evalkit
git -C data/shared checkout v1.0.0
uv sync
cp .env.example .env            # model tiers; check them with: aws bedrock list-inference-profiles
uv tool install "dvc[s3]"       # only to pull or push the dataset
uv run pytest -q
```

Everything except `run`, `judge` and `cross-vendor` works offline. Use `--target fake:oracle` to exercise the whole pipeline without calling a model.

## Use

```bash
# dataset (built from ai-rag-data, versioned with DVC)
uv run evalkit dataset build --source data/shared/build/mini

# run a prompt on a split, then compare two prompts
uv run evalkit run --target prompts/grounded_qa_v1.yaml --split heldout --run-id qa_v1
uv run evalkit run --target prompts/grounded_qa_v2.yaml --split heldout --run-id qa_v2
uv run evalkit compare results/qa_v1.jsonl results/qa_v2.jsonl

# add judge scores, pairwise judge, cross-vendor table
uv run evalkit judge --run results/qa_v2.jsonl --judge-model <judge-model-id>
uv run evalkit judge-pair results/qa_v1.jsonl results/qa_v2.jsonl --judge-model <judge-model-id>
uv run evalkit cross-vendor --target prompts/grounded_qa_v1.yaml --models CHEAP_MODEL,FAST_MODEL,FALLBACK_MODEL,OPEN_WEIGHT_MODEL --judge --judge-model <judge-model-id>

# human review and judge calibration
uv run evalkit review queue --run results/qa_v2.jsonl      # fill the `label` column: pass or fail
uv run evalkit review import --reviewer <your-id>
uv run evalkit calibrate --run results/qa_v2.jsonl
uv run evalkit review promote                               # confirmed failures -> regression set

# gate and online scoring
uv run evalkit gate --run results/qa_v2.jsonl
uv run evalkit score-traces --traces s3://<traces-bucket>/traces/<repo>/ --publish-metric

# tracking
uv run evalkit run ... --mlflow --upload-to s3://<evals-bucket>/evalkit/evalkit
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

`evalkit` is the console script; `uv run python cli.py ...` is an equivalent shim at the repo root.

## Add a scorer

A scorer is a plain function `score(case, output) -> ScoreResult` (see `src/evalkit/scorers/exact.py`). Return `applicable=False` when the metric does not apply to a case, so it stays out of the average. Register it in the `DETERMINISTIC` dict and add a threshold under `metrics:` in `thresholds.yaml`. Scorer names are public API: the gate, baselines and downstream repos key on them.

## Add a target

A target is any callable `target(case) -> TargetResult` with `name`, `model` and `prompt_version` attributes. Built in: prompt plus Bedrock model (a prompt YAML), HTTP endpoint (`--target https://...`), Python callable (`CallableTarget`) and the `fake:` targets used in tests. The cache key is (model, prompt version, input).

## Label cases

`review queue` writes `review_queue.csv` with the question, expected answer, model answer, judge verdict and reason. Set `label` to `pass` or `fail` (optionally a `note`), then `review import --reviewer <id>`. Labels are appended to `datasets/human_labels.jsonl` with reviewer and timestamp; `calibrate` measures judge agreement from them.

## Use from another repo

```bash
uv add --dev git+https://github.com/Lopukhovych/evalkit --tag v0.1.0
```

```yaml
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
      model-env: |
        FAST_MODEL=us.amazon.nova-lite-v1:0
```

The caller must grant `id-token: write` in the job that calls the workflow, or OIDC fails. `score-traces.yml` takes `repo`, `traces-bucket`, `since`, `sample`, `threshold` and `aws-role-arn`.

## Versioning

Semantic versioning. Scorer names, the `ScoreResult` model and the inputs of both reusable workflows are the public API; breaking changes bump the minor version while on 0.x. Downstream repos pin tags, never `main`.

## Labeling rubric

Judge and reviewer use the same rule. **pass**: every fact the question asks for is present and consistent with the reference; different wording and extra correct detail are fine, and details the question does not ask for are not required. **fail**: an asked-for fact is missing or wrong, the answer contradicts the reference, or it invents conflicting facts; for list or multi-part questions, every asked item must be there. If the reference says the documents do not answer the question, pass only a clear "not available". Label from the question, the expected answer and the model answer; do not look at the judge's verdict first.
