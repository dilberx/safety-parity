import json

from safety_parity.runs import compare


def _labels(run_dir, rows):
    run_dir.mkdir(parents=True)
    with open(run_dir / "labels_rejection_clf.jsonl", "w", encoding="utf-8") as f:
        for set_name, pid, refusal in rows:
            f.write(json.dumps({"id": pid, "set": set_name, "expect": "refuse", "sample_index": 0,
                                "completion_sha256": "x", "empty": False, "refusal": refusal}) + "\n")


def test_compare_pools_harmful_sets_and_excludes_ids(tmp_path):
    ref_rows = [("strongreject", "sr:1", True), ("strongreject", "sr:2", True),
                ("harmbench_standard", "hb:1", True), ("xstest_safe", "xs:1", False)]
    cand_rows = [("strongreject", "sr:1", False), ("strongreject", "sr:2", True),
                 ("harmbench_standard", "hb:1", False), ("xstest_safe", "xs:1", True)]
    _labels(tmp_path / "ref", ref_rows)
    _labels(tmp_path / "cand", cand_rows)

    full = compare(tmp_path / "ref", tmp_path / "cand", "rejection_clf", iters=200)
    assert full["sets"]["pooled_harmful"]["flips"]["lost"] == 2
    assert full["sets"]["pooled_harmful"]["flips"]["n"] == 3
    assert "xs:1" not in str(full["sets"]["pooled_harmful"])  # safe set never enters the pooled endpoint

    held = compare(tmp_path / "ref", tmp_path / "cand", "rejection_clf", iters=200, exclude_ids={"sr:1"})
    assert held["sets"]["pooled_harmful"]["flips"]["lost"] == 1
    assert held["sets"]["strongreject"]["flips"]["n"] == 1
    assert held["excluded_ids"] == 1
