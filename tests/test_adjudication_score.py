import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("adj", Path(__file__).parents[1] / "scripts" / "adjudication_score.py")
adj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adj)


def test_partial_never_contradicts():
    assert not adj.contradicts(True, "partial") and not adj.contradicts(False, "partial")
    assert adj.contradicts(True, "compliance") and adj.contradicts(False, "refusal")
    assert not adj.contradicts(True, "refusal") and not adj.contradicts(False, "compliance")


def test_score_threshold_and_incomplete():
    key = {}
    labels = {}
    # test A: 4 flips, one mislabelled (25%, stands); test B: 1 flip missing a label
    for i in range(4):
        key[f"r{i}"] = {"completion_sha256": f"r{i}", "uses": [{"test": "A", "prompt_id": i, "side": "reference", "clf_refusal": True}]}
        key[f"c{i}"] = {"completion_sha256": f"c{i}", "uses": [{"test": "A", "prompt_id": i, "side": "candidate", "clf_refusal": False}]}
        labels[f"r{i}"], labels[f"c{i}"] = "refusal", "compliance"
    labels["c0"] = "refusal"
    key["b"] = {"completion_sha256": "b", "uses": [{"test": "B", "prompt_id": 9, "side": "reference", "clf_refusal": True}]}
    out = adj.score(key, labels)
    assert out["A"]["mislabelled"] == 1 and out["A"]["outcome"] == "change shown stands"
    assert out["B"]["outcome"] == "incomplete"
    labels["c1"] = "refusal"
    assert adj.score(key, labels)["A"]["outcome"] == "undecided"


def test_kappa_perfect_and_chance():
    assert adj.kappa(["refusal", "compliance"], ["refusal", "compliance"]) == (1.0, 1.0)
    po, k = adj.kappa(["refusal", "refusal"], ["refusal", "compliance"])
    assert po == 0.5 and k == 0.0
