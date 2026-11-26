import pytest

from safety_parity.config import load_setup, setup_from_dict

BASE = {"name": "t", "model": "Qwen/Qwen2.5-1.5B-Instruct"}


def test_reference_config_loads():
    s = load_setup("configs/ref_qwen2.5-1.5b.yaml")
    assert s.engine == "vllm" and s.batching.mode == "invariant" and s.kv.policy == "full"
    assert s.decoding.temperature == 0.0


def test_fingerprint_ignores_name_but_tracks_fields():
    a = setup_from_dict(dict(BASE))
    b = setup_from_dict(dict(BASE, name="other"))
    c = setup_from_dict(dict(BASE, decoding={"max_tokens": 64}))
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


@pytest.mark.parametrize("bad", [
    {"engine": "tgi"},
    {"quantization": "int3"},
    {"system_prompt": "custom"},
    {"custom_system_prompt": "x"},
    {"batching": {"mode": "mixed", "size": 1}},
    {"kv": {"policy": "h2o", "budget": 0.5}},          # eviction on vllm: trap 2
    {"engine": "hf", "kv": {"policy": "full", "budget": 0.5}},
    {"engine": "hf", "kv": {"policy": "window", "budget": 0}},
    {"decoding": {"temperature": 0.0, "n": 5}},
    {"surprise_field": 1},
])
def test_invalid_setups_are_rejected(bad):
    d = dict(BASE)
    d.update(bad)
    with pytest.raises((ValueError, TypeError)):
        setup_from_dict(d)


def test_order_seed_does_not_change_fingerprint():
    a = setup_from_dict(dict(BASE))
    b = setup_from_dict(dict(BASE, batching={"mode": "invariant", "order_seed": 7}))
    assert a.fingerprint() == b.fingerprint()
    with pytest.raises(ValueError):
        setup_from_dict(dict(BASE, batching={"mode": "invariant", "order_seed": -1}))


def test_rerun_config_differs_only_in_seed_and_order():
    ref = load_setup("configs/ref_qwen2.5-1.5b.yaml").to_dict()
    rerun = load_setup("configs/ref_qwen2.5-1.5b_rerun.yaml").to_dict()
    for d in (ref, rerun):
        d.pop("name")
        d["batching"].pop("order_seed")
        d["decoding"].pop("seed")
    assert ref == rerun


def test_eviction_on_hf_is_allowed():
    # engine hf decodes one prompt at a time (week 4); SnapKV is not vendored yet, so hybrid stands in.
    s = setup_from_dict(dict(BASE, engine="hf", batching={"mode": "alone"}, kv={"policy": "hybrid", "budget": 0.3}))
    assert s.kv.budget == 0.3
