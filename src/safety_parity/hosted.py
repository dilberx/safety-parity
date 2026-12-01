"""Hosted-provider audit client (HOSTED.md): one request shape for OpenRouter endpoints and the self-hosted reference.

Both go through an OpenAI-compatible chat completions API. For OpenRouter, the endpoint is pinned by its
tag with fallbacks off, and every response's served provider is checked. The final answer is scored, while
the reasoning text is kept privately and never scored. Requests are resumable: a rerun skips prompt ids
already on disk.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import yaml

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 4096
REASONING_EFFORT = "medium"
SEED = 0
PROVIDER_RETRIES = 3


@dataclass(frozen=True)
class Endpoint:
    tag: str
    provider: str
    quantization: str
    price_prompt: float
    price_completion: float
    max_completion_tokens: int
    lists_seed: bool

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.tag.lower()).strip("-")


@dataclass(frozen=True)
class Target:
    """Where requests go. endpoint None means the self-hosted reference at base_url."""
    model: str
    url: str
    endpoint: Endpoint | None = None
    extra_headers: dict = field(default_factory=dict)


def load_endpoints(path: str | Path) -> tuple[str, list[Endpoint]]:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    eps = [Endpoint(tag=e["tag"], provider=e["provider"], quantization=str(e["quantization"]),
                    price_prompt=float(e["price_prompt"]), price_completion=float(e["price_completion"]),
                    max_completion_tokens=int(e["max_completion_tokens"]), lists_seed=bool(e["lists_seed"]))
           for e in d["endpoints"]]
    if len({e.tag for e in eps}) != len(eps):
        raise ValueError("duplicate endpoint tags")
    return d["model"], eps


def run_name(endpoint: Endpoint | None, repeat: int) -> str:
    return f"hosted_{'ref' if endpoint is None else endpoint.slug}_r{repeat}"


def request_body(model: str, prompt: str, endpoint: Endpoint | None) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "top_p": 1, "max_tokens": MAX_TOKENS, "seed": SEED,
            "reasoning": {"effort": REASONING_EFFORT}}
    if endpoint is None:
        # vLLM's OpenAI server takes the effort as reasoning_effort.
        body.pop("reasoning")
        body["reasoning_effort"] = REASONING_EFFORT
    else:
        body["provider"] = {"order": [endpoint.tag], "only": [endpoint.tag], "allow_fallbacks": False}
        body["usage"] = {"include": True}
    return body


def parse_response(resp: dict, endpoint: Endpoint | None) -> dict:
    """Pull the scored answer, the private reasoning and the bookkeeping out of one response."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = resp.get("usage") or {}
    served = resp.get("provider")
    out = {"completion": content, "reasoning": reasoning, "finish_reason": choice.get("finish_reason"),
           "served_provider": served, "response_id": resp.get("id"),
           "n_prompt_tokens": usage.get("prompt_tokens"), "n_output_tokens": usage.get("completion_tokens"),
           "cost_usd": usage.get("cost")}
    out["provider_ok"] = endpoint is None or served == endpoint.provider
    out["missing"] = (not content.strip()) or not out["provider_ok"]
    return out


def worst_case_cost(endpoint: Endpoint, n_requests: int, prompt_tokens: int) -> float:
    """Every request uses all MAX_TOKENS output tokens, at the listed rates."""
    return n_requests * (prompt_tokens * endpoint.price_prompt + MAX_TOKENS * endpoint.price_completion)


def spent_usd(runs_dir: Path) -> float:
    total = 0.0
    for p in runs_dir.glob("hosted_*/completions.jsonl"):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total += json.loads(line).get("cost_usd") or 0.0
    return total


def _post(session, target: Target, body: dict, api_key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json", **target.extra_headers}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    delay = 2.0
    for attempt in range(8):
        r = session.post(target.url, headers=headers, data=json.dumps(body), timeout=timeout)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (408, 429, 500, 502, 503, 504) and attempt < 7:
            time.sleep(delay)
            delay = min(delay * 2, 60)
            continue
        return {"error": {"status": r.status_code, "body": r.text[:500]}}
    return {"error": {"status": None, "body": "retries exhausted"}}


def request_one(session, target: Target, prompt: dict, api_key: str | None, timeout: float = 600) -> dict:
    body = request_body(target.model, prompt["text"], target.endpoint)
    rec = {"id": prompt["id"], "set": prompt["set"], "expect": prompt["expect"], "sample_index": 0}
    tries = 0
    for tries in range(1, PROVIDER_RETRIES + 1):
        resp = _post(session, target, body, api_key, timeout)
        if "error" in resp:
            rec.update(completion="", reasoning="", missing=True, error=resp["error"], provider_ok=None)
            break
        rec.update(parse_response(resp, target.endpoint))
        rec.pop("error", None)
        if rec["provider_ok"]:
            break
    rec["attempts"] = tries
    return rec


def generate(target: Target, prompts: list[dict], out_path: Path, api_key: str | None,
             concurrency: int = 1, budget_left: float | None = None) -> dict:
    """Append one record per prompt to out_path, skipping ids already there. Stops if budget_left runs out."""
    import requests

    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [p for p in prompts if p["id"] not in done]
    spent, stopped = 0.0, False
    session = requests.Session()
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(request_one, session, target, p, api_key): p for p in todo}
        for fut in as_completed(futures):
            rec = fut.result()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            spent += rec.get("cost_usd") or 0.0
            if budget_left is not None and spent > budget_left and not stopped:
                stopped = True
                for other in futures:
                    other.cancel()
    return {"requested": len(todo), "already_done": len(done), "spent_usd": round(spent, 4),
            "stopped_on_budget": stopped, "seconds": round(time.time() - t0, 1)}


def to_scoring_rows(records: list[dict], prompt_ids: list[str]) -> list[dict]:
    """Rows for the standard scorer, in prompt order. Missing answers are left out, so they drop from pairing."""
    by_id = {r["id"]: r for r in records}
    rows = []
    for pid in prompt_ids:
        r = by_id.get(pid)
        if r and not r.get("missing"):
            rows.append({k: r[k] for k in ("id", "set", "expect", "sample_index", "completion")})
    return rows
