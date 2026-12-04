"""Human-in-the-loop review: pick cases, write a CSV queue, import labels, promote failures.

Selection: every judge/deterministic disagreement, every low-confidence judge score, plus a
random share of the clear passes. Labels carry the reviewer id and a timestamp. Confirmed
failures are copied into datasets/regression.jsonl (split dev, tag regression) so they keep
being tested and the heldout split stays untouched.
"""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evalkit.models import Case, CaseResult

JUDGE = "judge_correctness"
FIELDS = [
    "case_id", "reason", "question", "expected_answer", "model_answer",
    "judge_value", "judge_reason", "label", "note",
]  # fmt: skip


def deterministic_pass(r: CaseResult) -> bool:
    abst = r.scores.get("abstention_match")
    cited = r.scores.get("cited_doc_f1")
    return bool(abst and abst.value == 1.0 and (cited is None or cited.value >= 0.5))


def select_for_review(
    results: Sequence[CaseResult], pass_rate: float = 0.07, seed: int = 42
) -> list[tuple[CaseResult, str]]:
    """Returns (result, why) pairs. Cases without a judge score are never selected as passes."""
    rng = random.Random(seed)
    picked: list[tuple[CaseResult, str]] = []
    for r in sorted(results, key=lambda x: x.case_id):
        judge = r.scores.get(JUDGE)
        if judge is None:
            continue
        judge_pass = judge.value >= 0.5
        if judge_pass != deterministic_pass(r):
            picked.append((r, "judge and deterministic scorers disagree"))
        elif judge.detail.get("low_confidence"):
            picked.append((r, "low-confidence judge score"))
        elif judge_pass and rng.random() < pass_rate:
            picked.append((r, "random check of a pass"))
    return picked


def write_queue(
    picked: Sequence[tuple[CaseResult, str]],
    cases: Mapping[str, Case],
    path: str | Path,
    blind: bool = False,
) -> int:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r, why in picked:
            c = cases[r.case_id]
            j = r.scores[JUDGE]
            w.writerow(
                {
                    "case_id": r.case_id,
                    "reason": why,
                    "question": c.input.question,
                    "expected_answer": c.expected.answer or "(should abstain)",
                    "model_answer": r.output.answer
                    or ("(abstained)" if r.output.abstained else ""),
                    "judge_value": "" if blind else j.value,
                    "judge_reason": "" if blind else j.detail.get("reason", ""),
                    "label": "",
                    "note": "",
                }
            )
    return len(picked)


def import_labels(
    csv_path: str | Path, reviewer: str, labels_path: str | Path, run_id: str | None = None
) -> int:
    """Append labelled rows (label = pass or fail) to the JSONL label store."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    new: list[dict[str, Any]] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["label"].strip().lower()
            if not label:
                continue
            if label not in {"pass", "fail"}:
                raise ValueError(f"{row['case_id']}: label must be pass or fail, got {label!r}")
            new.append(
                {"case_id": row["case_id"], "label": label, "note": row["note"],
                 "reviewer": reviewer, "timestamp": now, "run_id": run_id}
            )  # fmt: skip
    with Path(labels_path).open("a", encoding="utf-8") as f:
        for rec in new:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    return len(new)


def promote_failures(
    labels_path: str | Path, cases: Mapping[str, Case], out_path: str | Path
) -> int:
    """Copy human-confirmed failures into the regression set (idempotent)."""
    latest: dict[str, str] = {}
    for line in Path(labels_path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            latest[rec["case_id"]] = rec["label"]
    out = Path(out_path)
    existing = (
        {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()}
        if out.exists()
        else set()
    )
    added = 0
    with out.open("a", encoding="utf-8") as f:
        for cid, label in sorted(latest.items()):
            new_id = f"{cid}-reg"
            if label != "fail" or cid not in cases or new_id in existing:
                continue
            c = cases[cid].model_copy(deep=True)
            c.id, c.split = new_id, "dev"
            c.tags = sorted({*c.tags, "regression"})
            f.write(c.model_dump_json() + "\n")
            added += 1
    return added
