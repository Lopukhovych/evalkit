import json

from conftest import answer, make

from evalkit.cli import main
from evalkit.model_config import RetryableError, cost_usd
from evalkit.models import RunMeta, TargetResult
from evalkit.runner import Cache, load_run, run_cases, write_run
from evalkit.scorers.exact import DETERMINISTIC
from evalkit.targets import FakeTarget


class Flaky:
    name, model, prompt_version = "flaky", "m", "v1"

    def __init__(self, fail_times):
        self.fail_times, self.calls = fail_times, 0

    def __call__(self, case):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RetryableError("throttled")
        return TargetResult(raw=answer(), input_tokens=10, output_tokens=5)


def test_oracle_scores_perfectly(cases):
    results = run_cases(cases, FakeTarget("oracle"), DETERMINISTIC, concurrency=3)
    assert [r.case_id for r in results] == [c.id for c in cases]  # order preserved
    for r in results:
        assert r.scores["abstention_match"].value == 1.0
        assert r.scores["schema_valid"].value == 1.0


def test_abstainer_fails_answerable_cases(cases):
    results = run_cases(cases, FakeTarget("abstain"), DETERMINISTIC)
    wrong = [r for r in results if r.scores["abstention_match"].value == 0.0]
    assert len(wrong) == 8


def test_retries_then_succeeds_and_gives_up():
    sleeps = []
    ok = run_cases([make()], Flaky(2), DETERMINISTIC, retries=3, sleep=sleeps.append)[0]
    assert ok.error is None and len(sleeps) == 2 and sleeps[1] > sleeps[0]
    bad = run_cases([make()], Flaky(10), DETERMINISTIC, retries=2, sleep=sleeps.append)[0]
    assert "retries exhausted" in bad.error
    assert bad.scores["schema_valid"].value == 0.0  # an errored case scores as a failure


def test_cache_avoids_second_call(tmp_path):
    target, cache = Flaky(0), Cache(tmp_path / "cache")
    first = run_cases([make()], target, DETERMINISTIC, cache=cache)[0]
    second = run_cases([make()], target, DETERMINISTIC, cache=cache)[0]
    assert target.calls == 1 and not first.cached and second.cached
    assert first.scores == second.scores  # reproducible deterministic scores


def test_cost_uses_price_table_and_reports_unknown():
    prices = {"amazon.nova-lite-v1:0": {"input_per_1m": 0.06, "output_per_1m": 0.24}}
    assert cost_usd(prices, "us.amazon.nova-lite-v1:0", 1_000_000, 1_000_000) == 0.30
    assert cost_usd(prices, "some.other-model", 10, 10) is None


def test_write_and_load_run(tmp_path, cases):
    results = run_cases(cases, FakeTarget("oracle"), DETERMINISTIC)
    meta = RunMeta(
        run_id="r1",
        created_at="t",
        split="dev",
        n_cases=len(cases),
        target="fake",
        prompt_version="0",
        model="oracle",
    )
    path = write_run(results, meta, tmp_path)
    loaded, loaded_meta = load_run(path)
    assert loaded == results and loaded_meta == meta


def test_cli_run_compare_and_gate(tmp_path, dataset_file, capsys):
    out = tmp_path / "results"
    base = [
        "run",
        "--dataset",
        str(dataset_file),
        "--split",
        "dev",
        "--out-dir",
        str(out),
        "--no-cache",
        "--thresholds",
        "thresholds.yaml",
    ]
    assert main([*base, "--target", "fake:oracle", "--run-id", "good"]) == 0
    assert main([*base, "--target", "fake:abstain", "--run-id", "bad"]) == 0
    assert (out / "good.md").exists() and (out / "good.meta.json").exists()
    capsys.readouterr()

    assert main(["compare", str(out / "good.jsonl"), str(out / "bad.jsonl")]) == 0
    assert "abstention_match" in capsys.readouterr().out

    thresholds = str(__import__("pathlib").Path("thresholds.yaml"))
    baseline = str(tmp_path / "baseline.json")
    assert (
        main(
            [
                "gate",
                "--run",
                str(out / "good.jsonl"),
                "--baseline",
                baseline,
                "--thresholds",
                thresholds,
                "--write-baseline",
            ]
        )
        == 0
    )
    assert "abstention_match" in json.loads(open(baseline).read())["metrics"]
    assert (
        main(
            [
                "gate",
                "--run",
                str(out / "good.jsonl"),
                "--baseline",
                baseline,
                "--thresholds",
                thresholds,
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "gate",
                "--run",
                str(out / "bad.jsonl"),
                "--baseline",
                baseline,
                "--thresholds",
                thresholds,
            ]
        )
        == 1
    )  # the CI gate fails on a regression
