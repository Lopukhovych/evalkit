import math

import pytest

from evalkit import stats


def test_bootstrap_ci_brackets_the_mean_and_is_seeded():
    values = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1] * 10
    mean, lo, hi = stats.bootstrap_ci(values, seed=1)
    assert mean == pytest.approx(0.7) and lo < mean < hi
    assert stats.bootstrap_ci(values, seed=1) == (mean, lo, hi)
    assert stats.bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0, 1.0)
    assert all(math.isnan(x) for x in stats.bootstrap_ci([]))


def test_paired_bootstrap_detects_real_and_null_differences():
    a = [0.0] * 50 + [1.0] * 50
    better = [1.0] * 30 + [0.0] * 20 + [1.0] * 50
    res = stats.paired_bootstrap(a, better)
    assert res["delta"] == pytest.approx(0.3) and res["p"] < 0.01 and res["lo"] > 0
    same = stats.paired_bootstrap(a, a)
    assert same == {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1], [1, 2])


def test_mcnemar_exact():
    assert stats.mcnemar_exact([True] * 5, [True] * 5)["p"] == 1.0
    # 10 cases only B gets right, 0 only A: strongly significant
    res = stats.mcnemar_exact([False] * 10, [True] * 10)
    assert res["only_b"] == 10 and res["p"] == pytest.approx(2 / 2**10)
    # 5 vs 5 discordant: no evidence
    a = [True] * 5 + [False] * 5
    b = [False] * 5 + [True] * 5
    assert stats.mcnemar_exact(a, b)["p"] == 1.0
