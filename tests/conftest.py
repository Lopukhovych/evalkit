import json

import pytest

from evalkit.models import Case, CaseExpected, CaseInput, ContextDoc


def make(case_id="c1", answerable=True, doc_ids=("d1",), facts=("the limit is 10 MiB",), tags=()):
    return Case(
        id=case_id,
        input=CaseInput(question="q?", context=[ContextDoc(doc_id="d1", text="t")]),
        expected=CaseExpected(
            answer="The limit is 10 MiB.",
            answer_facts=list(facts) if answerable else [],
            doc_ids=list(doc_ids) if answerable else [],
            answerable=answerable,
        ),
        tags=list(tags),
        split="dev",
    )


@pytest.fixture
def cases():
    return [make(f"c{i}", tags=["basic"]) for i in range(8)] + [
        make(f"a{i}", answerable=False, tags=["abstain"]) for i in range(2)
    ]


@pytest.fixture
def dataset_file(tmp_path, cases):
    path = tmp_path / "grounded_qa.jsonl"
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    return path


def answer(**kw):
    return json.dumps(
        {"answer": "The limit is 10 MiB.", "cited_doc_ids": ["d1"], "abstain": False, **kw}
    )
