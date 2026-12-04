"""CI gate: fail when a metric is below its minimum or regresses against the baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_thresholds(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text()) or {}


def load_baseline(path: str | Path | None) -> dict[str, float]:
    if path and Path(path).exists():
        return json.loads(Path(path).read_text()).get("metrics", {})
    return {}


def write_baseline(summary: dict[str, Any], path: str | Path, run_id: str) -> None:
    data = {"run_id": run_id, "metrics": {k: v["mean"] for k, v in summary["metrics"].items()}}
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def evaluate(
    summary: dict[str, Any], thresholds: dict[str, Any], baseline: dict[str, float]
) -> tuple[bool, list[dict[str, Any]]]:
    """Returns (passed, rows). A metric with a rule that the run lacks fails the gate,
    unless the rule is marked `optional: true`."""
    rules = thresholds.get("metrics", {})
    tolerance = float(thresholds.get("tolerance", 0.0))
    rows, passed = [], True
    for name, rule in rules.items():
        m = summary["metrics"].get(name)
        if m is None and rule.get("optional"):
            rows.append(
                {"metric": name, "value": None, "verdict": "skipped", "why": "not in this run"}
            )
            continue
        if m is None:
            rows.append({"metric": name, "value": None, "verdict": "FAIL", "why": "missing"})
            passed = False
            continue
        value, why = m["mean"], []
        if value < rule.get("min", float("-inf")):
            why.append(f"below minimum {rule['min']}")
        if name in baseline and value < baseline[name] - tolerance:
            why.append(f"regressed from baseline {baseline[name]:.3f} (tolerance {tolerance})")
        verdict = "FAIL" if why else ("WARN" if value < rule.get("warn", float("-inf")) else "ok")
        passed = passed and not why
        rows.append({"metric": name, "value": value, "verdict": verdict, "why": "; ".join(why)})
    if summary["errors"] and thresholds.get("max_error_rate") is not None:
        rate = summary["errors"] / max(1, summary["n_cases"])
        if rate > thresholds["max_error_rate"]:
            passed = False
            rows.append(
                {"metric": "error_rate", "value": rate, "verdict": "FAIL", "why": "too many errors"}
            )
    return passed, rows


def render_rows(rows: list[dict[str, Any]], passed: bool) -> str:
    lines = ["| metric | value | verdict | note |", "|---|---|---|---|"]
    for r in rows:
        value = "-" if r["value"] is None else f"{r['value']:.3f}"
        lines.append(f"| {r['metric']} | {value} | {r['verdict']} | {r['why']} |")
    lines.append("")
    lines.append("**Gate passed**" if passed else "**Gate FAILED**")
    return "\n".join(lines) + "\n"
