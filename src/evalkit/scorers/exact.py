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

_STOP = frozenset(
    "a an and are as at be been by for from has have in is it its of on or that the their "
    "this to was were will with which who what when where".split()
)
# Some gold facts are grading rubrics ("The answer must state that X"); drop the lead-in and
# compare the content that follows.
_RUBRIC = re.compile(
    r"^the answer (must|should) (state|mention|say|include|indicate|note|explain|specify|"
    r"identify|provide|list|contain|reference|describe|confirm)( at some point)?( that)?\s+",
    re.IGNORECASE,
)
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


def fact_recall(case: Case, output: Output, threshold: float = 0.5) -> ScoreResult:
    """Lexical fact coverage. A gold fact counts as covered when at least `threshold` of its
    content tokens (stopwords removed) appear in the answer. This is a cheap proxy that misses
    paraphrase (the gold answers reach about 0.92 against their own facts at this threshold, so
    treat it as a floor check, not a quality score); the calibrated judge is the primary
    correctness metric. Not applicable to
    cases without facts (for example abstention cases)."""
    facts = case.expected.answer_facts
    if not facts:
        return ScoreResult(name="fact_recall", value=1.0, applicable=False)
    answer_tokens = set(normalize(output.answer).split())
    covered = 0
    for fact in facts:
        tokens = [t for t in normalize(_RUBRIC.sub("", fact)).split() if t not in _STOP]
        if not tokens or sum(t in answer_tokens for t in tokens) / len(tokens) >= threshold:
            covered += 1
    value = covered / len(facts)
    return ScoreResult(name="fact_recall", value=value, passed=value == 1.0)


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
    "fact_recall": fact_recall,
}

__all__ = [
    "DETERMINISTIC",
    "AnswerPayload",
    "Scorer",
    "abstention_match",
    "cited_doc_f1",
    "contains_facts",
    "extraction_f1",
    "fact_recall",
    "field_f1",
    "normalize",
    "regex_match",
    "schema_valid",
    "set_f1",
]
