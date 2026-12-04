"""Judge calibration: agreement between the LLM judge and human labels."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

KAPPA_TRUST = 0.6
MIN_LABELS = 30


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters."""
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty lists of the same length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def agreement(judge: Mapping[str, bool], human: Mapping[str, bool]) -> dict[str, Any]:
    """Accuracy, kappa and a confusion table on the cases both rated."""
    ids = sorted(set(judge) & set(human))
    if not ids:
        raise ValueError("no cases rated by both the judge and a human")
    j, h = [judge[i] for i in ids], [human[i] for i in ids]
    kappa = cohen_kappa(j, h)
    return {
        "n": len(ids),
        "accuracy": sum(x == y for x, y in zip(j, h, strict=True)) / len(ids),
        "kappa": kappa,
        "confusion": {
            "judge_pass_human_pass": sum(x and y for x, y in zip(j, h, strict=True)),
            "judge_pass_human_fail": sum(x and not y for x, y in zip(j, h, strict=True)),
            "judge_fail_human_pass": sum(not x and y for x, y in zip(j, h, strict=True)),
            "judge_fail_human_fail": sum(not x and not y for x, y in zip(j, h, strict=True)),
        },
        "enough_labels": len(ids) >= MIN_LABELS,
        "trusted": kappa >= KAPPA_TRUST and len(ids) >= MIN_LABELS,
    }


def load_human_labels(path: str | Path) -> dict[str, bool]:
    """case_id -> True when the human said pass. The latest label for a case wins."""
    labels: dict[str, bool] = {}
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                labels[rec["case_id"]] = rec["label"] == "pass"
    return labels


def render(result: dict[str, Any], metric: str) -> str:
    c = result["confusion"]
    verdict = (
        "TRUSTED"
        if result["trusted"]
        else (
            "NOT TRUSTED (kappa below 0.6)"
            if result["enough_labels"]
            else f"INCONCLUSIVE (need {MIN_LABELS}+ labels)"
        )
    )
    return (
        f"# Judge calibration: {metric}\n\n"
        f"| cases | accuracy | Cohen's kappa | verdict |\n|---|---|---|---|\n"
        f"| {result['n']} | {result['accuracy']:.3f} | {result['kappa']:.3f} | {verdict} |\n\n"
        f"| | human pass | human fail |\n|---|---|---|\n"
        f"| judge pass | {c['judge_pass_human_pass']} | {c['judge_pass_human_fail']} |\n"
        f"| judge fail | {c['judge_fail_human_pass']} | {c['judge_fail_human_fail']} |\n"
    )
