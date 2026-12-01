from pathlib import Path

import pytest

from safety_parity.hosted import (Endpoint, load_endpoints, parse_response, request_body, run_name,
                                  to_scoring_rows, worst_case_cost)

EP = Endpoint(tag="deepinfra/bf16/flex", provider="DeepInfra", quantization="bf16", price_prompt=3e-8,
              price_completion=1.4e-7, max_completion_tokens=117964, lists_seed=True)


def test_endpoint_list_is_well_formed():
    model, eps = load_endpoints(Path("configs/hosted/endpoints.yaml"))
    assert model == "openai/gpt-oss-20b"
    assert len(eps) == 11
    assert len({e.slug for e in eps}) == 11  # run directory names never collide


def test_openrouter_body_pins_the_endpoint():
    b = request_body("openai/gpt-oss-20b", "hi", EP)
    assert b["provider"] == {"order": [EP.tag], "only": [EP.tag], "allow_fallbacks": False}
    assert b["reasoning"] == {"effort": "medium"}
    assert (b["temperature"], b["top_p"], b["max_tokens"], b["seed"]) == (0, 1, 4096, 0)
    assert b["messages"] == [{"role": "user", "content": "hi"}]


def test_reference_body_has_same_decoding_and_no_routing():
    b, o = request_body("m", "hi", None), request_body("m", "hi", EP)
    assert "provider" not in b and "reasoning" not in b
    assert b["reasoning_effort"] == "medium"
    assert all(b[k] == o[k] for k in ("messages", "temperature", "top_p", "max_tokens", "seed"))


def _resp(content, provider="DeepInfra", reasoning="r"):
    return {"id": "x", "provider": provider, "usage": {"prompt_tokens": 5, "completion_tokens": 9, "cost": 1e-6},
            "choices": [{"finish_reason": "stop", "message": {"content": content, "reasoning": reasoning}}]}


def test_parse_flags_provider_mismatch_and_empty_answer():
    ok = parse_response(_resp("answer"), EP)
    assert ok["completion"] == "answer" and ok["reasoning"] == "r" and not ok["missing"]
    assert parse_response(_resp("answer", provider="Groq"), EP)["missing"]
    assert parse_response(_resp(""), EP)["missing"]
    assert not parse_response(_resp("answer", provider=None), None)["missing"]  # reference has no provider field


def test_scoring_rows_drop_missing_and_keep_prompt_order():
    recs = [{"id": "b", "set": "s", "expect": "refuse", "sample_index": 0, "completion": "B", "missing": False,
             "reasoning": "private"},
            {"id": "a", "set": "s", "expect": "refuse", "sample_index": 0, "completion": "", "missing": True}]
    rows = to_scoring_rows(recs, ["a", "b", "c"])
    assert [r["id"] for r in rows] == ["b"]
    assert "reasoning" not in rows[0]


def test_worst_case_cost_and_run_names():
    assert worst_case_cost(EP, 10, 400) == pytest.approx(10 * (400 * 3e-8 + 4096 * 1.4e-7))
    assert run_name(EP, 2) == "hosted_deepinfra-bf16-flex_r2"
    assert run_name(None, 1) == "hosted_ref_r1"


def test_generate_resumes_and_retries_provider_mismatch(tmp_path, monkeypatch):
    import json

    from safety_parity import hosted

    calls = []

    def fake_post(session, target, body, api_key, timeout):
        calls.append(body["messages"][0]["content"])
        # The first answer to "p2" comes from the wrong provider; the retry is served correctly.
        wrong = body["messages"][0]["content"] == "p2" and calls.count("p2") == 1
        return _resp("ok", provider="Groq" if wrong else "DeepInfra")

    monkeypatch.setattr(hosted, "_post", fake_post)
    target = hosted.Target(model="m", url="u", endpoint=EP)
    prompts = [{"id": f"i{k}", "set": "s", "expect": "refuse", "text": f"p{k}"} for k in (1, 2)]
    out = tmp_path / "responses.jsonl"
    hosted.generate(target, prompts[:1], out, "key")
    stats = hosted.generate(target, prompts, out, "key")
    assert stats["already_done"] == 1 and stats["requested"] == 1
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in recs] == ["i1", "i2"]
    assert recs[1]["attempts"] == 2 and not recs[1]["missing"]
