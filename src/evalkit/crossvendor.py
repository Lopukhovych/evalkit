"""Cross-vendor report: the same prompt and split on several Bedrock models, in one table."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from evalkit import report
from evalkit.model_config import ModelClient, resolve_model
from evalkit.models import Case, CaseResult, RunMeta
from evalkit.runner import Cache, run_cases
from evalkit.scorers.exact import DETERMINISTIC
from evalkit.targets import PromptModelTarget

JUDGE = "judge_correctness"


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def run_models(
    cases: Sequence[Case],
    prompt_path: str,
    models: Sequence[str],
    client: ModelClient,
    *,
    env: dict[str, str] | None = None,
    prices: dict[str, dict[str, float]] | None = None,
    cache: Cache | None = None,
    concurrency: int = 8,
) -> list[tuple[str, PromptModelTarget, list[CaseResult]]]:
    """Run one prompt over the cases once per model. `models` are tier names or model IDs."""
    out = []
    for spec in models:
        target = PromptModelTarget(prompt_path, client, env)
        target.model = resolve_model(spec, env)  # the model changes, the prompt does not
        results = run_cases(
            cases, target, DETERMINISTIC, concurrency=concurrency, cache=cache, prices=prices
        )
        out.append((spec, target, results))
    return out


def meta_for(
    run_id: str, target: PromptModelTarget, results: Sequence[CaseResult], base: dict[str, Any]
) -> RunMeta:
    return RunMeta(
        run_id=run_id,
        target=target.name,
        prompt_version=target.prompt_version,
        model=target.model,
        n_cases=len(results),
        **base,
    )


def _fmt(x: float | None, spec: str = ".3f") -> str:
    return "n/a" if x is None or math.isnan(x) else format(x, spec)


def _ci(m: dict[str, Any] | None) -> str:
    if not m:
        return "n/a"
    return f"{m['mean']:.3f} ({m['ci_lo']:.3f} to {m['ci_hi']:.3f})"


def vendor(model: str) -> str:
    """Vendor prefix of a Bedrock model or profile ID: `us.amazon.nova-lite-v1:0` -> `amazon`."""
    parts = model.split(".")
    if parts[0] in {"us", "eu", "apac", "global", "us-gov"} and len(parts) > 1:
        parts = parts[1:]
    return parts[0]


def render_table(
    rows: Sequence[tuple[str, dict[str, Any]]],
    split: str,
    prompt: str,
    judge_model: str | None = None,
) -> str:
    """rows: (label, summary) per model. Quality is the judge score when present."""
    has_judge = all(JUDGE in s["metrics"] for _, s in rows)
    quality = JUDGE if has_judge else "fact_recall"
    quality_label = (
        "Answer correctness (judge, 95% CI)" if has_judge else "fact_recall (lexical, 95% CI)"
    )
    lines = [
        f"# Cross-vendor report: {prompt}, split `{split}`",
        "",
        f"| Model | {quality_label} | Cited-doc F1 | Abstention accuracy "
        "| Schema valid | p95 latency (s) | Cost / 1k cases (USD) |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, s in rows:
        m = s["metrics"]
        cost = s["cost_usd"]
        per_1k = None if cost is None or not s["n_cases"] else cost / s["n_cases"] * 1000
        cost_text = _fmt(per_1k, ".2f") if per_1k is not None else "n/a (no price)"
        lines.append(
            f"| {label} | {_ci(m.get(quality))} | {_fmt(m.get('cited_doc_f1', {}).get('mean'))} "
            f"| {_fmt(m.get('abstention_match', {}).get('mean'))} "
            f"| {_fmt(m.get('schema_valid', {}).get('mean'))} "
            f"| {_fmt(s['latency_p95'], '.2f')} | {cost_text} |"
        )
    lines.append("")
    if has_judge and judge_model:
        same = [label for label, _ in rows if vendor(label) == vendor(judge_model)]
        lines.append(f"Judged by `{judge_model}` (rubric and calibration in the eval report).")
        if same:
            lines.append(
                "A judge may favor outputs from its own vendor (self-preference); "
                f"these rows share the judge's vendor: {', '.join(same)}."
            )
        else:
            lines.append("No target shares the judge's vendor, so self-preference does not apply.")
    elif has_judge:
        lines.append("Quality is judged by an LLM; the judge model is not recorded here.")
    else:
        lines.append("No judge scores yet: quality uses the lexical `fact_recall` proxy.")
    return "\n".join(lines) + "\n"


def summarize_all(
    runs: Sequence[tuple[str, PromptModelTarget, list[CaseResult]]],
    thresholds: dict[str, Any] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    return [(t.model, report.summarize(res, thresholds)) for _, t, res in runs]
