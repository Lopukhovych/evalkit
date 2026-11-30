"""Deterministic scorers.

Normalization (applied before any text comparison): Unicode NFKC, lowercase,
punctuation replaced by spaces, whitespace collapsed. It hides differences in case,
spacing and punctuation, and it also hides number formatting like "2,5" vs "2.5"
(both become two tokens), so numeric facts are compared on the normalized token
sequence. It does not handle synonyms or paraphrase; that is the judge's job.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any

from evalkit.models import AnswerPayload, Case, Output, ScoreResult

Scorer = Callable[[Case, Output], ScoreResult]

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return _SPACE.sub(" ", _PUNCT.sub(" ", text)).strip()


def set_f1(expected: Iterable[str], predicted: Iterable[str]) -> float:
    """F1 between two sets. Two empty sets score 1.0; one empty set scores 0.0."""
    e, p = set(expected), set(predicted)
    if not e and not p:
        return 1.0
    if not e or not p:
        return 0.0
    tp = len(e & p)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(p), tp / len(e)
    return 2 * precision * recall / (precision + recall)


def abstention_match(case: Case, output: Output) -> ScoreResult:
    """1.0 when the model abstains exactly on the unanswerable cases."""
    expected_abstain = not case.expected.answerable
    ok = output.valid and output.abstained == expected_abstain
    return ScoreResult(
        name="abstention_match",
        value=float(ok),
        passed=ok,
        detail={"expected_abstain": expected_abstain, "abstained": output.abstained},
    )


def cited_doc_f1(case: Case, output: Output) -> ScoreResult:
    """F1 of cited doc_ids against the expected documents."""
    score = set_f1(case.expected.doc_ids, output.cited_doc_ids) if output.valid else 0.0
    return ScoreResult(
        name="cited_doc_f1",
        value=score,
        detail={
            "expected": sorted(case.expected.doc_ids),
            "cited": sorted(set(output.cited_doc_ids)),
        },
    )


def schema_valid(case: Case, output: Output) -> ScoreResult:
    """1.0 when the raw text parsed into the required JSON payload."""
    return ScoreResult(name="schema_valid", value=float(output.valid), passed=output.valid)


def contains_facts(case: Case, output: Output) -> ScoreResult:
    """Fraction of expected answer facts found (normalized substring) in the answer."""
    facts = case.expected.answer_facts
    if not facts:
        return ScoreResult(name="contains_facts", value=1.0, passed=True)
    answer = normalize(output.answer)
    hits = [f for f in facts if normalize(f) and normalize(f) in answer]
    value = len(hits) / len(facts)
    return ScoreResult(
        name="contains_facts",
        value=value,
        passed=value == 1.0,
        detail={"missing": [f for f in facts if f not in hits]},
    )


def regex_match(pattern: str, name: str = "regex_match") -> Scorer:
    """Build a scorer that passes when `pattern` matches the answer (case-insensitive)."""
    compiled = re.compile(pattern, re.IGNORECASE)

    def score(case: Case, output: Output) -> ScoreResult:
        ok = bool(compiled.search(output.answer))
        return ScoreResult(name=name, value=float(ok), passed=ok, detail={"pattern": pattern})

    return score


_EXACT_FIELDS = {"owner", "date"}


def field_f1(gold: dict[str, Any], pred: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Field-level F1 for extraction. Scalar fields (owner, date) are exact match after
    normalization; list fields are set F1 over normalized items. Returns (mean, per-field)."""
    per_field: dict[str, float] = {}
    for key, expected in gold.items():
        if key in {"doc_id", "labeled_by", "labeled_on"}:
            continue
        got = pred.get(key)
        if key in _EXACT_FIELDS or isinstance(expected, str):
            per_field[key] = float(normalize(str(got or "")) == normalize(str(expected)))
        else:
            per_field[key] = set_f1(
                (normalize(x) for x in expected), (normalize(x) for x in (got or []))
            )
    mean = sum(per_field.values()) / len(per_field) if per_field else 1.0
    return mean, per_field


def extraction_f1(case: Case, output: Output) -> ScoreResult:
    mean, per_field = field_f1(case.expected.fields, output.fields)
    return ScoreResult(name="extraction_f1", value=mean, detail={"per_field": per_field})


# Registry used by the runner; new scorers drop in here without touching the runner.
DETERMINISTIC: dict[str, Scorer] = {
    "abstention_match": abstention_match,
    "cited_doc_f1": cited_doc_f1,
    "schema_valid": schema_valid,
    "contains_facts": contains_facts,
}

__all__ = [
    "DETERMINISTIC",
    "AnswerPayload",
    "Scorer",
    "abstention_match",
    "cited_doc_f1",
    "contains_facts",
    "extraction_f1",
    "field_f1",
    "normalize",
    "regex_match",
    "schema_valid",
    "set_f1",
]
