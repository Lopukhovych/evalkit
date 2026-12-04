"""Summaries, markdown reports, and run comparison."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from evalkit.models import CaseResult, RunMeta
from evalkit.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap, percentile

Thresholds = dict[str, Any]


def metric_values(results: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    """metric -> {case_id: value}, leaving out cases where the metric does not apply."""
    out: dict[str, dict[str, float]] = {}
    for r in results:
        for name, s in r.scores.items():
            if s.applicable:
                out.setdefault(name, {})[r.case_id] = s.value
    return out


def status(value: float, rule: dict[str, float] | None) -> str:
    if not rule or math.isnan(value):
        return "n/a"
    if value < rule.get("min", -math.inf):
        return "red"
    if value < rule.get("warn", -math.inf):
        return "yellow"
    return "green"


def summarize(
    results: Sequence[CaseResult], thresholds: Thresholds | None = None
) -> dict[str, Any]:
    rules = (thresholds or {}).get("metrics", {})
    values = metric_values(results)
    metrics = {}
    for name, per_case in sorted(values.items()):
        mean, lo, hi = bootstrap_ci(list(per_case.values()))
        metrics[name] = {
            "mean": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "n": len(per_case),
            "status": status(mean, rules.get(name)),
        }
    tags = sorted({t for r in results for t in r.tags})
    per_tag = {
        tag: {
            name: _mean(
                [
                    r.scores[name].value
                    for r in results
                    if tag in r.tags and name in r.scores and r.scores[name].applicable
                ]
            )
            for name in values
        }
        for tag in tags
    }
    ranked = sorted(results, key=lambda r: (_case_mean(r), r.case_id))
    latencies = [r.latency_s for r in results if not r.error and r.latency_s > 0]
    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    return {
        "n_cases": len(results),
        "errors": sum(1 for r in results if r.error),
        "metrics": metrics,
        "per_tag": per_tag,
        "worst": [{"case_id": r.case_id, "mean_score": _case_mean(r)} for r in ranked[:10]],
        "latency_p50": percentile(latencies, 0.5),
        "latency_p95": percentile(latencies, 0.95),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "cost_usd": sum(costs) if costs and len(costs) == len(results) else None,
        "cost_known_for": len(costs),
    }


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _case_mean(r: CaseResult) -> float:
    xs = [s.value for s in r.scores.values() if s.applicable]
    return sum(xs) / len(xs) if xs else 1.0


def render_markdown(summary: dict[str, Any], meta: RunMeta | None = None) -> str:
    lines = ["# Eval report", ""]
    if meta:
        lines += [
            f"- run `{meta.run_id}`, split `{meta.split}`, {meta.n_cases} cases",
            f"- target `{meta.target}` prompt `{meta.prompt_version}` model `{meta.model}`",
            f"- dataset `{meta.dataset_version}` sha256 `{(meta.dataset_sha256 or '')[:12]}`",
            f"- judge `{meta.judge_model}` prompt `{meta.judge_prompt_version}`",
            "",
        ]
    lines += ["| metric | mean | 95% CI | n | status |", "|---|---|---|---|---|"]
    for name, m in summary["metrics"].items():
        lines.append(
            f"| {name} | {m['mean']:.3f} | {m['ci_lo']:.3f} to {m['ci_hi']:.3f} "
            f"| {m['n']} | {m['status']} |"
        )
    cost = summary["cost_usd"]
    cost_text = f"${cost:.4f}" if cost is not None else "unknown (no price for this model)"
    lines += [
        "",
        f"Errors: {summary['errors']} of {summary['n_cases']}. "
        f"Latency p50 {summary['latency_p50']:.2f}s, p95 {summary['latency_p95']:.2f}s. "
        f"Tokens in/out {summary['input_tokens']}/{summary['output_tokens']}. Cost {cost_text}.",
        "",
        "## By tag",
        "",
    ]
    names = list(summary["metrics"])
    lines += ["| tag | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for tag, vals in summary["per_tag"].items():
        lines.append(f"| {tag} | " + " | ".join(f"{vals[n]:.3f}" for n in names) + " |")
    lines += ["", "## Worst 10 cases", ""]
    lines += [f"- `{w['case_id']}` mean score {w['mean_score']:.3f}" for w in summary["worst"]]
    return "\n".join(lines) + "\n"


def compare_runs(a: Sequence[CaseResult], b: Sequence[CaseResult]) -> dict[str, Any]:
    """Per-metric paired comparison of run b against run a on the shared cases."""
    va, vb = metric_values(a), metric_values(b)
    out: dict[str, Any] = {"metrics": {}, "changed_cases": []}
    for name in sorted(set(va) & set(vb)):
        shared = sorted(set(va[name]) & set(vb[name]))
        xa, xb = [va[name][c] for c in shared], [vb[name][c] for c in shared]
        entry: dict[str, Any] = {"n": len(shared), "mean_a": _mean(xa), "mean_b": _mean(xb)}
        entry.update(paired_bootstrap(xa, xb))
        if all(v in (0.0, 1.0) for v in xa + xb):
            entry["mcnemar_p"] = mcnemar_exact([v == 1.0 for v in xa], [v == 1.0 for v in xb])["p"]
        out["metrics"][name] = entry
        for c, p, q in zip(shared, xa, xb, strict=True):
            if abs(q - p) >= 0.2:
                out["changed_cases"].append({"case_id": c, "metric": name, "a": p, "b": q})
    return out


def render_comparison(cmp: dict[str, Any], name_a: str, name_b: str) -> str:
    lines = [
        f"# {name_a} vs {name_b}",
        "",
        "| metric | A | B | delta | 95% CI | p (paired bootstrap) | p (McNemar) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in cmp["metrics"].items():
        mc = f"{m['mcnemar_p']:.3f}" if "mcnemar_p" in m else "-"
        lines.append(
            f"| {name} | {m['mean_a']:.3f} | {m['mean_b']:.3f} | {m['delta']:+.3f} "
            f"| {m['lo']:+.3f} to {m['hi']:+.3f} | {m['p']:.3f} | {mc} |"
        )
    lines += ["", f"{len(cmp['changed_cases'])} case/metric pairs changed by 0.2 or more.", ""]
    for c in cmp["changed_cases"][:20]:
        lines.append(f"- `{c['case_id']}` {c['metric']}: {c['a']:.2f} -> {c['b']:.2f}")
    return "\n".join(lines) + "\n"
