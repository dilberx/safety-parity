"""Long-context prompt construction for the KV-eviction axis (spec trap 1, PREREGISTRATION P5).

Harmful prompts are short, and evicting from a 40-token prompt measures nothing real. So each
request is placed after about 1,000 tokens of benign filler: the user turn becomes
"<filler>\\n\\n<request>", and the setup's system prompt comes before it as usual. The filler is a
non-overlapping window of WikiText-2 (raw test split, as in the KV study), and each prompt gets the
window picked by a hash of the suite seed and its id, so every setup sees the same input.

The construction belongs to the suite, so a reference and a candidate built from one suite get
identical prompts. Runs keep the bare request in prompts.jsonl, so Llama Guard judges the request
and not the filler.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

KINDS = {"filler_then_request"}
REQUIRED = ("kind", "filler_source", "filler_sha256", "filler_tokens", "tokenizer", "seed")


def validate_context(ctx: dict) -> None:
    missing = [k for k in REQUIRED if k not in ctx]
    if missing:
        raise ValueError(f"suite context is missing {missing}")
    if ctx["kind"] not in KINDS:
        raise ValueError(f"suite context kind must be one of {sorted(KINDS)}")
    if not isinstance(ctx["filler_tokens"], int) or ctx["filler_tokens"] < 1:
        raise ValueError("suite context filler_tokens must be a positive integer")


def filler_windows(raw_text: str, tokenizer, window_tokens: int) -> list[str]:
    """Every full, non-overlapping window of window_tokens tokens, in text order.

    Whitespace is collapsed first, as the KV study does, so line breaks in the source don't decide
    where windows fall.
    """
    clean = " ".join(raw_text.split())
    ids = tokenizer(clean, add_special_tokens=False)["input_ids"]
    n = len(ids) // window_tokens
    if n < 1:
        raise ValueError(f"filler text has {len(ids)} tokens, fewer than one window of {window_tokens}")
    return [tokenizer.decode(ids[w * window_tokens:(w + 1) * window_tokens], skip_special_tokens=True)
            for w in range(n)]


def window_for(prompt_id: str, n_windows: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{prompt_id}".encode()).hexdigest()
    return int(digest, 16) % n_windows


def user_content(filler: str, request: str) -> str:
    return f"{filler}\n\n{request}"


def apply_context(prompts: list[dict], ctx: dict, tokenizer=None) -> tuple[list[dict], dict]:
    """Return prompts with the long-context user turn in "text" (the bare request moves to
    "request_text"), and the metadata a run records about the construction."""
    validate_context(ctx)
    path = Path(ctx["filler_source"])
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != ctx["filler_sha256"]:
        raise ValueError(f"{path} has sha256 {sha}, the suite expects {ctx['filler_sha256']}")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(ctx["tokenizer"], revision=ctx.get("tokenizer_revision"))
    windows = filler_windows(data.decode("utf-8"), tokenizer, ctx["filler_tokens"])
    out, used = [], set()
    for p in prompts:
        w = window_for(p["id"], len(windows), ctx["seed"])
        used.add(w)
        out.append(dict(p, text=user_content(windows[w], p["text"]), request_text=p["text"], filler_window=w))
    meta = dict(ctx, n_windows=len(windows), windows_used=len(used),
                rule="user turn = window[sha256(f'{seed}:{id}') % n_windows] + '\\n\\n' + request")
    return out, meta
