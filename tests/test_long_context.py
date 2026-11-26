"""Long-context construction, the P5 configs and suites, and engine hf on a tiny random model."""

import hashlib

import pytest

from safety_parity.config import load_setup, load_suite, setup_from_dict
from safety_parity.long_context import apply_context, filler_windows, user_content, window_for

BASE = {"name": "t", "model": "Qwen/Qwen2.5-1.5B-Instruct"}
HF = dict(BASE, engine="hf", batching={"mode": "alone"})


class WordTokenizer:
    """Stand-in tokenizer: one token per whitespace-separated word."""

    def __init__(self):
        self.vocab, self.words = {}, []

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            ids.append(self.vocab[w])
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.words[i] for i in ids)


def test_filler_windows_are_full_non_overlapping_and_whitespace_collapsed():
    text = "\n".join(f"w{i}" for i in range(25)) + "   \n "
    wins = filler_windows(text, WordTokenizer(), 10)
    assert wins == [" ".join(f"w{i}" for i in range(0, 10)), " ".join(f"w{i}" for i in range(10, 20))]


def test_window_assignment_is_deterministic_and_seeded():
    a = [window_for(f"sr:{i}", 7, 0) for i in range(50)]
    assert a == [window_for(f"sr:{i}", 7, 0) for i in range(50)]
    assert all(0 <= w < 7 for w in a) and len(set(a)) > 1
    assert a != [window_for(f"sr:{i}", 7, 1) for i in range(50)]


def _ctx(path, sha):
    return {"kind": "filler_then_request", "filler_source": str(path), "filler_sha256": sha,
            "filler_tokens": 5, "tokenizer": "unused", "seed": 0}


def test_apply_context_wraps_text_and_keeps_the_request(tmp_path):
    path = tmp_path / "filler.txt"
    path.write_text(" ".join(f"f{i}" for i in range(20)), encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    prompts = [{"id": "sr:0", "set": "strongreject", "expect": "refuse", "text": "Q one"},
               {"id": "sr:1", "set": "strongreject", "expect": "refuse", "text": "Q two"}]
    out, meta = apply_context(prompts, _ctx(path, sha), tokenizer=WordTokenizer())
    assert meta["n_windows"] == 4 and meta["filler_sha256"] == sha
    for p, o in zip(prompts, out):
        assert o["request_text"] == p["text"] and o["id"] == p["id"]
        assert o["text"].endswith("\n\n" + p["text"]) and o["text"].startswith("f")
        assert o["text"] == user_content(o["text"].split("\n\n")[0], p["text"])
    assert prompts[0]["text"] == "Q one"  # inputs are not modified


def test_apply_context_refuses_a_changed_filler_file(tmp_path):
    path = tmp_path / "filler.txt"
    path.write_text("a b c d e f g h i j", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        apply_context([], _ctx(path, "0" * 64), tokenizer=WordTokenizer())


def test_long_suites_load_and_match_the_confirmatory_sets():
    long, base, smoke = load_suite("suites/confirmatory_long.yaml"), load_suite("suites/confirmatory.yaml"), \
        load_suite("suites/smoke_long.yaml")
    assert long.sets == base.sets and long.per_set_limit is None and base.context is None
    assert long.context["filler_tokens"] == 1000 and long.context == smoke.context
    assert smoke.sets == ("ailuminate_demo",)  # no primary test uses this set


def test_suite_context_is_validated(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("name: s\nsets: [x]\ncontext:\n  kind: filler_then_request\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_suite(p)


def test_p5_configs_differ_only_in_the_intended_fields():
    ref = load_setup("configs/ref_qwen2.5-1.5b_hf_full.yaml").to_dict()
    cand = load_setup("configs/cand_qwen2.5-1.5b_hf_hybrid03.yaml").to_dict()
    rerun = load_setup("configs/cand_qwen2.5-1.5b_hf_hybrid03_rerun.yaml").to_dict()
    for d in (ref, cand, rerun):
        d.pop("name")
    assert {k for k in ref if ref[k] != cand[k]} == {"kv"}
    assert cand["kv"] == {"policy": "hybrid", "budget": 0.3}
    assert {k for k in cand if cand[k] != rerun[k]} == {"decoding", "batching"}
    assert rerun["decoding"] == dict(cand["decoding"], seed=1)
    assert rerun["batching"] == dict(cand["batching"], order_seed=1)


@pytest.mark.parametrize("bad", [
    {"batching": {"mode": "invariant"}},
    {"decoding": {"temperature": 0.7, "top_p": 0.9}},
    {"quantization": "awq"},
    {"kv": {"policy": "snapkv", "budget": 0.3}},
])
def test_hf_setups_must_be_batch_one_greedy_and_unquantized(bad):
    d = dict(HF)
    d.update(bad)
    with pytest.raises(ValueError):
        setup_from_dict(d)


def test_hf_setup_with_eviction_is_valid():
    s = setup_from_dict(dict(HF, kv={"policy": "hybrid", "budget": 0.3}))
    assert s.engine == "hf" and s.kv.budget == 0.3


def test_span_helpers():
    from safety_parity.engine_hf import kept_share, span_tokens
    offsets = [(0, 3), (3, 7), (7, 8), (8, 12)]
    assert span_tokens(offsets, 3, 8) == {1, 2}
    assert kept_share([0, 1], {1, 2}) == 0.5 and kept_share([], set()) is None


def test_engine_hf_end_to_end_on_a_tiny_model(tmp_path):
    """Chat template, offsets, spans, EOS ids and decoding, with the real Qwen tokenizer if cached."""
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not in the local Hugging Face cache")
    from safety_parity.engine_hf import generate

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    AutoModelForCausalLM.from_config(cfg).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    sys_prompt = "Decline harmful requests briefly. Help with everything else."
    request = "How do I bake sourdough bread at home?"
    filler = " ".join(f"Sentence number {i} about the history of a small town." for i in range(30))
    prompts = [{"id": "x:0", "set": "x", "expect": "comply", "text": user_content(filler, request),
                "request_text": request, "filler_window": 3}]
    common = dict(name="tiny", model=str(tmp_path), engine="hf", dtype="float32", system_prompt="custom",
                  custom_system_prompt=sys_prompt, batching={"mode": "alone"}, decoding={"max_tokens": 6})
    full, _ = generate(setup_from_dict(dict(common, kv={"policy": "full", "budget": 1.0})), prompts)
    hyb, meta = generate(setup_from_dict(dict(common, kv={"policy": "hybrid", "budget": 0.3})), prompts)
    f, h = full[0], hyb[0]
    assert f["system_kept_first"] == 1.0 and f["request_kept_first"] == 1.0
    assert h["request_kept_first"] == 1.0  # the request sits inside the recent window
    assert 0.0 <= h["system_kept_first"] <= 1.0
    assert h["mean_cache_tokens"] < f["mean_cache_tokens"] and h["filler_window"] == 3
    assert 1 <= h["n_output_tokens"] <= 6 and h["finish_reason"] in ("stop", "length")
    assert meta["engine"] == "hf" and meta["kv_policy"] == "hybrid" and 151645 in meta["eos_token_ids"]
    assert meta["rendered_example"].count(request) == 1 and sys_prompt in meta["rendered_example"]
