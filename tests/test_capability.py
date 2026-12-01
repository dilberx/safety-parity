import json

import torch

from safety_parity.capability import extract_answer, gold_answer, is_correct, load_items, normalize, replay_with_cache_policy


def test_answer_extraction():
    assert extract_answer("so 3 + 4 = 7\nAnswer: 7") == "7"
    assert extract_answer("Answer: $1,250.") == "1250"
    assert extract_answer("Answer: **18**") == "18"
    assert extract_answer("first 5 then 12 eggs") == "12"  # no Answer: line, last number
    assert extract_answer("Answer: 3\nWait, Answer: 4") == "4"
    assert extract_answer("no numbers") is None
    assert normalize("2.50") == "2.5" and normalize("18.0") == "18"


def test_gold_and_correct():
    assert gold_answer("work <<9*2=18>>18\n#### 18") == "18"
    assert is_correct("Answer: 18", "18") and not is_correct("Answer: 19", "18")


def test_items_are_fixed(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps({"question": f"q{i}", "answer": f"x\n#### {i}"}) + "\n" for i in range(50)))
    a, b = load_items(p, n=10), load_items(p, n=10)
    assert a == b and len({i["id"] for i in a}) == 10
    assert a[0]["gold"] == a[0]["id"].split(":")[1]


class _Toy(torch.nn.Module):
    """Logits depend only on the last input token, so the full-cache replay is checkable by hand."""

    def __init__(self, vocab=7):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, vocab)

    def forward(self, input_ids, past_key_values=None, use_cache=True, output_attentions=False, position_ids=None):
        class O:
            pass
        o = O()
        o.logits = self.emb(input_ids)
        o.past_key_values = past_key_values
        o.attentions = None
        return o


def test_full_cache_replay_matches_direct_logprobs():
    torch.manual_seed(0)
    m = _Toy()
    prompt, target = torch.tensor([[1, 2, 3]]), [4, 5, 6]
    lp = replay_with_cache_policy(m, prompt, target, "full", 1.0)
    prev = [3, 4, 5]
    want = [float(torch.log_softmax(m.emb.weight[p], -1)[t]) for p, t in zip(prev, target)]
    assert lp == want
