"""Core data models. Scorers are plain functions: score(case, output) -> ScoreResult."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


class ContextDoc(BaseModel):
    doc_id: str
    text: str


class CaseInput(BaseModel):
    question: str
    context: list[ContextDoc] = Field(default_factory=list)
    tenant: str = "enterprise"


class CaseExpected(BaseModel):
    answer: str = ""
    answer_facts: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    answerable: bool = True
    fields: dict[str, Any] = Field(default_factory=dict)  # extraction gold


class Case(BaseModel):
    id: str
    input: CaseInput
    expected: CaseExpected
    tags: list[str] = Field(default_factory=list)
    split: Literal["dev", "heldout"]


class AnswerPayload(BaseModel):
    """The JSON object the target model must return."""

    answer: str | None = None
    cited_doc_ids: list[str] = Field(default_factory=list)
    abstain: bool = False


class Output(BaseModel):
    """A parsed model output. `valid` is False when the raw text was not a valid payload."""

    raw: str = ""
    answer: str = ""
    cited_doc_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    valid: bool = True
    fields: dict[str, Any] = Field(default_factory=dict)


class ScoreResult(BaseModel):
    name: str
    value: float  # 0.0 - 1.0
    passed: bool | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


def parse_output(raw: str) -> Output:
    """Parse the model's raw text into an Output. Tolerates a fenced ```json block."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    try:
        payload = AnswerPayload.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError):
        return Output(raw=raw, valid=False)
    return Output(
        raw=raw,
        answer=payload.answer or "",
        cited_doc_ids=payload.cited_doc_ids,
        abstained=payload.abstain,
    )
