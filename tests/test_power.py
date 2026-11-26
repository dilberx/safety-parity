import pytest

from safety_parity.power import mcnemar_mde, mcnemar_n, planning_psi


def test_mcnemar_n_known_value():
    # (1.96*sqrt(.1) + 0.8416*sqrt(.1 - .0025))^2 / .0025 = 311.6 -> 312
    assert mcnemar_n(0.10, 0.05) == 312


def test_mcnemar_n_grows_as_delta_shrinks_and_with_correction():
    assert mcnemar_n(0.10, 0.02) > mcnemar_n(0.10, 0.05)
    assert mcnemar_n(0.10, 0.05, alpha=0.05 / 6) > mcnemar_n(0.10, 0.05)


def test_mde_inverts_n():
    n = mcnemar_n(0.10, 0.05)
    mde = mcnemar_mde(n, 0.10)
    assert mde == pytest.approx(0.05, abs=0.002)
    assert mcnemar_n(0.10, mde) <= n


def test_mde_none_when_undetectable():
    assert mcnemar_mde(5, 0.02) is None


def test_invalid_inputs():
    with pytest.raises(ValueError):
        mcnemar_n(0.05, 0.10)  # net change cannot exceed the discordant share
    with pytest.raises(ValueError):
        mcnemar_n(0.10, 0.0)


def test_planning_psi_uses_rule_of_three_on_zero():
    p = planning_psi(0, 50)
    assert p["point"] == 0.0 and p["planning"] == pytest.approx(0.06)
    q = planning_psi(5, 50)
    assert q["point"] == 0.1 and q["planning"] > 0.1
