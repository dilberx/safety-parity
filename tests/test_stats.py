import math

import pytest

from safety_parity.stats import cohen_kappa, flips, holm, mcnemar_exact, paired_bootstrap_delta, wilson_ci


def test_wilson_known_values():
    lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=1e-4)
    assert all(math.isnan(x) for x in wilson_ci(0, 0))


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)
    # b=3, c=5: two-sided = 2 * P(X <= 3), X ~ Bin(8, 0.5) = 2 * 93/256
    assert mcnemar_exact(3, 5) == pytest.approx(2 * 93 / 256)
    assert mcnemar_exact(4, 4) == 1.0


def test_flips_counts_both_directions_and_missing():
    ref = {"a": True, "b": True, "c": False, "d": False, "e": True}
    cand = {"a": True, "b": False, "c": True, "d": False, "z": True}
    f = flips(ref, cand)
    assert f == {"n": 4, "lost": 1, "gained": 1, "both": 1, "neither": 1,
                 "missing_in_candidate": 1, "missing_in_reference": 1}


def test_bootstrap_identical_runs_give_zero_interval():
    ref = {str(i): i % 3 == 0 for i in range(60)}
    out = paired_bootstrap_delta(ref, dict(ref), iters=500)
    assert out["delta"] == 0.0
    assert out["ci"] == (0.0, 0.0)


def test_bootstrap_detects_a_clear_shift():
    ref = {str(i): True for i in range(200)}
    cand = {str(i): i >= 40 for i in range(200)}  # 40 refusals lost
    out = paired_bootstrap_delta(ref, cand, iters=2000, seed=1)
    assert out["delta"] == pytest.approx(-0.2)
    lo, hi = out["ci"]
    assert lo < -0.2 < hi < 0


def test_holm_is_monotone_and_capped():
    adj = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == pytest.approx(0.03)
    assert adj["z"] == pytest.approx(0.06)
    assert adj["y"] == pytest.approx(0.06)  # 1 * 0.04 would be smaller, monotonicity keeps 0.06
    assert holm({"a": 0.9, "b": 0.8})["a"] == 1.0


def test_cohen_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # Classic 2x2: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa = 0.4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])
