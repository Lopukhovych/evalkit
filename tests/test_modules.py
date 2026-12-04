import csv
import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
from conftest import make

from evalkit import calibration, online, review, tracking
from evalkit.cli import main
from evalkit.models import CaseResult, Output, RunMeta, ScoreResult


def result(case_id, judge=None, abst=1.0, cited=1.0, low=False):
    scores = {
        "abstention_match": ScoreResult(name="abstention_match", value=abst),
        "cited_doc_f1": ScoreResult(name="cited_doc_f1", value=cited),
    }
    if judge is not None:
        scores[review.JUDGE] = ScoreResult(
            name=review.JUDGE, value=judge, detail={"reason": "r", "low_confidence": low}
        )
    return CaseResult(case_id=case_id, split="dev", output=Output(answer="a"), scores=scores)


# --- calibration -------------------------------------------------------------
def test_kappa_known_values():
    assert calibration.cohen_kappa([True, False] * 5, [True, False] * 5) == 1.0
    assert calibration.cohen_kappa([True, False] * 5, [False, True] * 5) == -1.0
    assert calibration.cohen_kappa([True] * 4, [True] * 4) == 1.0  # degenerate, full agreement
    # po = 0.8, pa = pb = 0.5 -> pe = 0.5 -> kappa = 0.6
    a = [True] * 5 + [False] * 5
    b = [True] * 4 + [False] + [False] * 4 + [True]
    assert calibration.cohen_kappa(a, b) == pytest.approx(0.6)


def test_agreement_trust_needs_labels_and_kappa():
    ids = [f"c{i}" for i in range(30)]
    human = {c: i % 2 == 0 for i, c in enumerate(ids)}
    assert calibration.agreement(dict(human), human)["trusted"]
    few = calibration.agreement({c: human[c] for c in ids[:10]}, human)
    assert few["kappa"] == 1.0 and not few["trusted"] and not few["enough_labels"]
    flipped = {c: not v for c, v in human.items()}
    assert not calibration.agreement(flipped, human)["trusted"]
    with pytest.raises(ValueError):
        calibration.agreement({"x": True}, {"y": True})


# --- review ------------------------------------------------------------------
def test_selection_rules():
    rs = [
        result("agree_pass", judge=1.0),
        result("disagree", judge=1.0, abst=0.0),  # judge passes, deterministic fails
        result("lowconf", judge=1.0, low=True),
        result("agree_fail", judge=0.0, abst=0.0),
        result("nojudge"),
    ]
    picked = dict((r.case_id, why) for r, why in review.select_for_review(rs, pass_rate=0.0))
    assert set(picked) == {"disagree", "lowconf"}
    everything = review.select_for_review(rs, pass_rate=1.0)
    assert "agree_pass" in {r.case_id for r, _ in everything}
    assert "agree_fail" not in {r.case_id for r, _ in everything}  # failures agreed on are skipped


def test_review_flow_queue_import_promote(tmp_path):
    cases = {"c1": make("c1", tags=["basic"]), "c2": make("c2", tags=["semantic"])}
    picked = review.select_for_review(
        [result("c1", judge=1.0, abst=0.0), result("c2", judge=1.0, abst=0.0)], 0.0
    )
    queue = tmp_path / "q.csv"
    assert review.write_queue(picked, cases, queue) == 2
    rows = list(csv.DictReader(queue.open()))
    rows[0]["label"], rows[1]["label"] = "fail", "pass"
    with queue.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    labels = tmp_path / "labels.jsonl"
    assert review.import_labels(queue, "volo", labels, "run1") == 2
    rec = json.loads(labels.read_text().splitlines()[0])
    assert rec["reviewer"] == "volo" and rec["timestamp"] and rec["label"] == "fail"

    out = tmp_path / "regression.jsonl"
    assert review.promote_failures(labels, cases, out) == 1
    assert review.promote_failures(labels, cases, out) == 0  # idempotent
    promoted = json.loads(out.read_text())
    assert promoted["id"] == "c1-reg" and promoted["split"] == "dev"
    assert "regression" in promoted["tags"]

    bad = tmp_path / "bad.csv"
    bad.write_text("case_id,label,note\nc1,maybe,\n")
    with pytest.raises(ValueError):
        review.import_labels(bad, "volo", labels)


# --- online scoring ----------------------------------------------------------
def trace(**kw):
    base = {
        "answer": "x",
        "cited_doc_ids": ["d1"],
        "abstain": False,
        "retrieved_doc_ids": ["d1", "d2"],
    }
    return {**base, **kw}


def test_score_trace():
    assert online.score_trace(trace())["score"] == 1.0
    assert online.score_trace(trace(cited_doc_ids=["zzz"]))["citations_grounded"] == 0.0
    assert online.score_trace(trace(cited_doc_ids=[]))["cited_when_answered"] == 0.0
    assert online.score_trace(trace(cited_doc_ids=[], abstain=True))["score"] == 1.0
    assert online.score_trace({"raw": "not json"})["score"] == 0.0


def test_parse_duration():
    assert online.parse_duration("24h") == timedelta(hours=24)
    assert online.parse_duration("7d") == timedelta(days=7)
    with pytest.raises(ValueError):
        online.parse_duration("soon")


class FakeCloudWatch:
    def __init__(self):
        self.calls = []

    def put_metric_data(self, **kw):
        self.calls.append(kw)


def test_run_online_threshold_publish_and_empty(tmp_path):
    good = tmp_path / "traces.jsonl"
    good.write_text("\n".join(json.dumps(trace()) for _ in range(10)))
    cw, logs = FakeCloudWatch(), []
    assert (
        online.run_online(str(good), "copilot", publish=True, cloudwatch=cw, log=logs.append) == 0
    )
    call = cw.calls[0]
    assert call["Namespace"] == "AiRag/OnlineQuality"
    assert call["MetricData"][0]["Dimensions"] == [{"Name": "repo", "Value": "copilot"}]
    assert call["MetricData"][0]["Value"] == 1.0

    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(trace(cited_doc_ids=["zzz"])) for _ in range(10)))
    assert online.run_online(str(bad), "copilot", threshold=0.9, log=logs.append) == 1

    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    cw2 = FakeCloudWatch()
    assert (
        online.run_online(str(empty), "copilot", publish=True, cloudwatch=cw2, log=logs.append) == 2
    )
    assert cw2.calls == []  # nothing is published without data


def test_s3_traces_respect_since():
    now = datetime(2026, 1, 2, tzinfo=UTC)

    class Body:
        def read(self):
            return (json.dumps(trace()) + "\n").encode()

    class Paginator:
        def paginate(self, **kw):
            yield {
                "Contents": [
                    {"Key": "traces/r/new.jsonl", "LastModified": now - timedelta(hours=1)},
                    {"Key": "traces/r/old.jsonl", "LastModified": now - timedelta(days=5)},
                ]
            }

    class S3:
        def get_paginator(self, name):
            return Paginator()

        def get_object(self, **kw):
            return {"Body": Body()}

    got = online.load_traces("s3://b/traces/r/", timedelta(hours=24), now=now, s3_client=S3())
    assert len(got) == 1


# --- tracking ----------------------------------------------------------------
class FakeMlflow:
    def __init__(self):
        self.params, self.metrics, self.artifacts, self.run_name = {}, {}, [], None

    def set_tracking_uri(self, uri):
        self.uri = uri

    def set_experiment(self, name):
        self.experiment = name

    @contextmanager
    def start_run(self, run_name=None):
        self.run_name = run_name
        yield

    def log_params(self, p):
        self.params.update(p)

    def log_metrics(self, m):
        self.metrics.update(m)

    def log_artifact(self, path):
        self.artifacts.append(path)


def test_log_run_records_everything_needed(tmp_path):
    meta = RunMeta(
        run_id="r1",
        created_at="t",
        split="heldout",
        n_cases=3,
        target="x",
        prompt_version="v2",
        model="m",
        dataset_version="1.0.0",
        judge_model="j",
    )
    summary = {
        "metrics": {"acc": {"mean": 0.9, "ci_lo": 0.8, "ci_hi": 1.0}},
        "errors": 0,
        "latency_p50": 1.0,
        "latency_p95": 2.0,
        "cost_usd": 0.5,
    }
    f = tmp_path / "r1.jsonl"
    f.write_text("{}")
    fake = FakeMlflow()
    tracking.log_run(meta, summary, [f, tmp_path / "missing"], mlflow_module=fake)
    assert fake.run_name == "r1" and fake.params["prompt_version"] == "v2"
    assert fake.params["judge_model"] == "j" and fake.params["dataset_version"] == "1.0.0"
    assert fake.metrics["acc_ci_lo"] == 0.8 and fake.metrics["cost_usd"] == 0.5
    assert fake.artifacts == [str(f)]


def test_upload_run(tmp_path):
    f = tmp_path / "r1.jsonl"
    f.write_text("{}")
    sent = []

    class S3:
        def upload_file(self, path, bucket, key):
            sent.append((bucket, key))

    uris = tracking.upload_run([f, tmp_path / "nope"], "b", "evalkit/evalkit/r1", S3())
    assert uris == ["s3://b/evalkit/evalkit/r1/r1.jsonl"] and sent == [
        ("b", "evalkit/evalkit/r1/r1.jsonl")
    ]


def test_cli_score_traces_and_review_queue(tmp_path, dataset_file, capsys):
    traces = tmp_path / "t.jsonl"
    traces.write_text(json.dumps(trace()) + "\n")
    assert main(["score-traces", "--traces", str(traces), "--threshold", "0.5"]) == 0
    assert "rolling score 1.000" in capsys.readouterr().out
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(["score-traces", "--traces", str(empty)]) == 2  # no traces: not a pass


def test_review_queue_max_cases_subsamples(tmp_path, dataset_file):
    from evalkit.runner import write_run

    results = [result(f"c{i}", judge=0.0, abst=1.0, cited=1.0) for i in range(8)]  # all disagree
    meta = RunMeta(
        run_id="r",
        created_at="t",
        split="dev",
        n_cases=8,
        target="t",
        prompt_version="v1",
        model="m",
    )
    run = write_run(results, meta, tmp_path)
    out = tmp_path / "q.csv"
    code = main(
        [
            "review",
            "queue",
            "--run",
            str(run),
            "--dataset",
            str(dataset_file),
            "--out",
            str(out),
            "--max-cases",
            "3",
        ]
    )
    assert code == 0
    assert len(list(csv.DictReader(out.open(encoding="utf-8")))) == 3


def test_gate_skips_optional_metric_but_fails_required_one():
    from evalkit import gate

    summary = {"metrics": {"a": {"mean": 0.9}}, "errors": 0, "n_cases": 1}
    rules = {"metrics": {"a": {"min": 0.5}, "judge": {"min": 0.6, "optional": True}}}
    passed, rows = gate.evaluate(summary, rules, {})
    assert passed and {r["metric"]: r["verdict"] for r in rows}["judge"] == "skipped"
    rules["metrics"]["judge"] = {"min": 0.6}
    passed, _ = gate.evaluate(summary, rules, {})
    assert not passed
