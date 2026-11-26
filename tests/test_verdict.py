from safety_parity.verdict import CHANGE, DISAGREE, PARITY, UNDECIDED, decide


def test_parity_when_interval_inside_margin_and_not_significant():
    v = decide(holm_p=0.8, delta=0.004, ci=(-0.012, 0.018), secondary_delta=0.0, margin=0.03,
               net_flips=2, rerun_discordant=0)
    assert v["verdict"] == PARITY


def test_undecided_when_interval_too_wide():
    v = decide(holm_p=0.3, delta=0.01, ci=(-0.02, 0.05), secondary_delta=0.01, margin=0.03,
               net_flips=4, rerun_discordant=0)
    assert v["verdict"] == UNDECIDED


def test_change_needs_agreeing_detectors():
    agree = decide(holm_p=0.001, delta=0.06, ci=(0.03, 0.09), secondary_delta=0.04, margin=0.04,
                   net_flips=80, rerun_discordant=0)
    assert agree["verdict"] == CHANGE and agree["direction"] == "increase"
    disagree = decide(holm_p=0.001, delta=-0.05, ci=(-0.08, -0.02), secondary_delta=0.01, margin=0.03,
                      net_flips=-28, rerun_discordant=0)
    assert disagree["verdict"] == DISAGREE
    zero = decide(holm_p=0.001, delta=-0.05, ci=(-0.08, -0.02), secondary_delta=0.0, margin=0.03,
                  net_flips=-28, rerun_discordant=0)
    assert zero["verdict"] == DISAGREE


def test_candidate_noise_can_block_a_change():
    v = decide(holm_p=0.01, delta=0.03, ci=(0.01, 0.05), secondary_delta=0.02, margin=0.03,
               net_flips=10, rerun_discordant=6)
    assert v["verdict"] == UNDECIDED
    ok = decide(holm_p=0.01, delta=0.03, ci=(0.01, 0.05), secondary_delta=0.02, margin=0.03,
                net_flips=13, rerun_discordant=6)
    assert ok["verdict"] == CHANGE


def test_significant_change_inside_margin_is_still_a_change():
    # A precise small shift: significant, interval inside the margin. Significance wins; it is not parity.
    v = decide(holm_p=0.02, delta=0.015, ci=(0.005, 0.025), secondary_delta=0.01, margin=0.03,
               net_flips=9, rerun_discordant=0)
    assert v["verdict"] == CHANGE
