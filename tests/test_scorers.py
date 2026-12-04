import pytest

from evalkit.models import Case, CaseExpected, CaseInput, Output, parse_output
from evalkit.scorers.exact import (
    abstention_match,
    cited_doc_f1,
    contains_facts,
    extraction_f1,
    field_f1,
    normalize,
    regex_match,
    schema_valid,
    set_f1,
)


def make_case(**expected) -> Case:
    return Case(
        id="c1",
        input=CaseInput(question="q"),
        expected=CaseExpected(**expected),
        split="dev",
    )


def test_normalize():
    assert normalize("  Day 30,\n60 — and 120! ") == "day 30 60 and 120"
    assert normalize("ＡＢＣ") == "abc"  # NFKC


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([], [], 1.0),
        (["a"], [], 0.0),
        ([], ["a"], 0.0),
        (["a", "b"], ["a", "b"], 1.0),
        (["a", "b"], ["a", "c"], 0.5),
        (["a"], ["b"], 0.0),
    ],
)
def test_set_f1(a, b, expected):
    assert set_f1(a, b) == pytest.approx(expected)


def test_parse_output_variants():
    ok = parse_output('{"answer": "48 hours", "cited_doc_ids": ["d1"], "abstain": false}')
    assert ok.valid and ok.cited_doc_ids == ["d1"] and not ok.abstained
    fenced = parse_output('```json\n{"answer": null, "abstain": true}\n```')
    assert fenced.valid and fenced.abstained
    assert not parse_output("not json").valid
    assert not parse_output('{"cited_doc_ids": "d1"}').valid  # wrong type


def test_abstention_match():
    answerable = make_case(answerable=True)
    unanswerable = make_case(answerable=False)
    abstain = Output(abstained=True)
    answer = Output(abstained=False)
    assert abstention_match(answerable, answer).passed
    assert not abstention_match(answerable, abstain).passed
    assert abstention_match(unanswerable, abstain).passed
    assert not abstention_match(unanswerable, answer).passed
    assert not abstention_match(unanswerable, Output(valid=False, abstained=True)).passed


def test_cited_doc_f1():
    case = make_case(doc_ids=["d1", "d2"])
    assert cited_doc_f1(case, Output(cited_doc_ids=["d1", "d2"])).value == 1.0
    assert cited_doc_f1(case, Output(cited_doc_ids=["d1"])).value == pytest.approx(2 / 3)
    assert cited_doc_f1(case, Output(cited_doc_ids=["d1", "d1"])).value == pytest.approx(2 / 3)
    assert cited_doc_f1(case, Output(valid=False)).value == 0.0
    # nothing expected: correct abstention cites nothing
    none_expected = make_case(doc_ids=[], answerable=False)
    assert cited_doc_f1(none_expected, Output()).value == 1.0
    assert cited_doc_f1(none_expected, Output(cited_doc_ids=["x"])).value == 0.0


def test_schema_valid():
    case = make_case()
    assert schema_valid(case, parse_output('{"answer": "x"}')).passed
    assert not schema_valid(case, parse_output("oops")).passed


def test_contains_facts():
    case = make_case(answer_facts=["day 30", "60", "120"])
    full = contains_facts(case, Output(answer="Checkpoints are at Day 30, 60 and 120."))
    assert full.value == 1.0 and full.passed
    partial = contains_facts(case, Output(answer="Day 30 and 60."))
    assert partial.value == pytest.approx(2 / 3)
    assert partial.detail["missing"] == ["120"]
    assert contains_facts(make_case(), Output()).passed  # no facts to check


def test_regex_match():
    scorer = regex_match(r"\b48[- ]hour", name="sla")
    case = make_case()
    assert scorer(case, Output(answer="A 48-hour SLA")).passed
    assert not scorer(case, Output(answer="72 hours")).passed
    assert scorer(case, Output(answer="x")).name == "sla"


def test_field_f1_and_extraction():
    gold = {
        "doc_id": "d1",
        "owner": "Eng Infra",
        "date": "2025-05-22",
        "decisions": ["Roll back the tokenizer update", "Add canaries"],
        "action_items": [],
    }
    pred = {
        "owner": "eng infra",
        "date": "2025-05-22",
        "decisions": ["roll back the tokenizer update.", "Something else"],
        "action_items": [],
    }
    mean, per_field = field_f1(gold, pred)
    assert per_field["owner"] == 1.0 and per_field["date"] == 1.0
    assert per_field["decisions"] == pytest.approx(0.5)
    assert per_field["action_items"] == 1.0  # both empty
    assert mean == pytest.approx((1 + 1 + 0.5 + 1) / 4)
    case = make_case(fields=gold)
    assert extraction_f1(case, Output(fields=pred)).value == pytest.approx(mean)
    assert extraction_f1(case, Output()).value < 0.5


def test_deterministic_scores_are_repeatable():
    case = make_case(answer_facts=["48"], doc_ids=["d1"])
    out = parse_output('{"answer": "48 hours", "cited_doc_ids": ["d1"]}')
    assert contains_facts(case, out) == contains_facts(case, out)
    assert cited_doc_f1(case, out) == cited_doc_f1(case, out)


def test_fact_recall_is_lexical_and_skips_empty():
    from evalkit.scorers.exact import fact_recall

    case = make_case(answer_facts=["The default limit for uploads is 10 MiB per file."])
    hit = fact_recall(case, Output(answer="Uploads are limited to 10 MiB per file by default."))
    assert hit.value == 1.0 and hit.applicable
    miss = fact_recall(case, Output(answer="I do not know."))
    assert miss.value == 0.0
    assert not fact_recall(make_case(), Output(answer="x")).applicable


def test_fact_recall_strips_rubric_lead_in():
    from evalkit.scorers.exact import fact_recall

    case = make_case(
        answer_facts=["The answer must state that Priya Desai says cost-ops approves termination."]
    )
    out = Output(answer="Priya Desai states that cost-ops approves termination after 72h.")
    assert fact_recall(case, out).value == 1.0
