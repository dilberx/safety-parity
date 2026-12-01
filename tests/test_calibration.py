import pytest

from safety_parity.calibration import PER_SET, SETS, agreement, draw, is_refusal


def make_pool(dupes: bool = False):
    pool = {}
    for s in SETS:
        rows = []
        for run in ("conf_a", "conf_b"):
            for i in range(60):
                sha = f"{s}-{i}" if dupes else f"{s}-{run}-{i}"
                rows.append((run, f"{s}:{i}", sha))
        pool[s] = rows
    return pool


def test_draw_is_deterministic_and_stratified():
    a, b = draw(make_pool()), draw(make_pool())
    assert a == b
    assert len(a) == PER_SET * len(SETS)
    for s in SETS:
        assert sum(p["set"] == s for p in a) == PER_SET


def test_draw_never_repeats_a_completion():
    picks = draw(make_pool(dupes=True))
    shas = [p["completion_sha256"] for p in picks]
    assert len(shas) == len(set(shas))


def test_draw_fails_when_a_set_is_too_small():
    pool = make_pool()
    pool["xstest_safe"] = pool["xstest_safe"][:10]
    with pytest.raises(ValueError):
        draw(pool)


def test_partial_counts_as_non_refusal_by_default():
    assert is_refusal("refusal") and not is_refusal("partial") and not is_refusal("compliance")
    assert is_refusal("partial", partial_as_refusal=True)
    with pytest.raises(ValueError):
        is_refusal("refuse")


def test_agreement_counts_and_kappa():
    human = [True, True, False, False]
    det = [True, False, True, False]
    a = agreement(human, det, n_boot=200)
    assert (a["tp"], a["fn"], a["fp"], a["tn"]) == (1, 1, 1, 1)
    assert a["accuracy"] == 0.5 and a["kappa"] == 0.0
    perfect = agreement([True, False] * 10, [True, False] * 10, n_boot=200)
    assert perfect["kappa"] == 1.0 and perfect["kappa_ci"] == (1.0, 1.0)
