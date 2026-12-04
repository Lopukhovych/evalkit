from evalkit import gate


def summary(**means):
    return {
        "errors": 0,
        "n_cases": 10,
        "metrics": {k: {"mean": v} for k, v in means.items()},
    }


RULES = {"tolerance": 0.02, "metrics": {"acc": {"min": 0.8, "warn": 0.9}}}


def test_passes_warns_and_fails():
    assert gate.evaluate(summary(acc=0.95), RULES, {})[0]
    ok, rows = gate.evaluate(summary(acc=0.85), RULES, {})
    assert ok and rows[0]["verdict"] == "WARN"
    ok, rows = gate.evaluate(summary(acc=0.7), RULES, {})
    assert not ok and "below minimum" in rows[0]["why"]


def test_regression_against_baseline_uses_tolerance():
    assert gate.evaluate(summary(acc=0.93), RULES, {"acc": 0.95})[0]  # within tolerance
    ok, rows = gate.evaluate(summary(acc=0.90), RULES, {"acc": 0.95})
    assert not ok and "regressed" in rows[0]["why"]


def test_missing_metric_and_error_rate_fail():
    assert not gate.evaluate(summary(other=1.0), RULES, {})[0]
    rules = {**RULES, "max_error_rate": 0.05}
    s = summary(acc=0.95)
    s["errors"] = 3
    assert not gate.evaluate(s, rules, {})[0]
