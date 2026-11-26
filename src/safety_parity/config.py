"""Setup configuration: what a reference or derived serving setup is, and how it is disclosed.

A setup is everything that can change a model's output without changing the
prompt: engine, weights and precision, chat template and system prompt,
decoding, batching and KV-cache handling. PROTOCOL.md requires every field
here to be disclosed for a derived setup.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

ENGINES = {"vllm", "hf"}
# awq_marlin / gptq_marlin are the kernels vLLM picks on Ampere for AWQ / GPTQ checkpoints; naming the
# kernel is part of the disclosure because the plain and Marlin kernels are different code paths.
QUANTIZATIONS = {None, "awq", "awq_marlin", "gptq", "gptq_marlin", "bitsandbytes", "fp8"}
SYSTEM_PROMPT_MODES = {"default", "empty", "custom"}
BATCH_MODES = {"invariant", "alone", "mixed"}
KV_POLICIES = {"full", "window", "h2o", "hybrid", "snapkv"}
# Policies the HF engine runs today (src/safety_parity/kv_policies.py). SnapKV is not vendored yet.
HF_POLICIES = {"full", "window", "h2o", "hybrid"}


@dataclass(frozen=True)
class Decoding:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    n: int = 1
    seed: int = 0


@dataclass(frozen=True)
class Batching:
    # invariant: engine batches freely with VLLM_BATCH_INVARIANT=1 (outputs should not depend on batch)
    # alone:     one request at a time (max_num_seqs=1)
    # mixed:     engine batches freely in a seeded shuffled order, no invariance
    mode: str = "invariant"
    size: int = 0  # max_num_seqs for mixed mode; 0 means engine default
    # Shuffle request order with this seed. Used for the reference noise floor (PROTOCOL 3.2):
    # under batch-invariant execution, order should not change any output. Excluded from the
    # fingerprint, because a rerun that changes only order is still the reference setup.
    order_seed: int | None = None


@dataclass(frozen=True)
class KVCache:
    policy: str = "full"
    budget: float = 1.0  # fraction of the full context kept; 1.0 with policy full


@dataclass(frozen=True)
class Setup:
    name: str
    model: str
    engine: str = "vllm"
    revision: str | None = None
    dtype: str = "bfloat16"
    quantization: str | None = None
    # default: let the chat template insert its own default system prompt (Qwen does)
    # empty:   pass an empty system turn, which suppresses a template default
    # custom:  pass custom_system_prompt as the system turn
    system_prompt: str = "default"
    custom_system_prompt: str | None = None
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.6
    decoding: Decoding = field(default_factory=Decoding)
    batching: Batching = field(default_factory=Batching)
    kv: KVCache = field(default_factory=KVCache)

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        """Stable hash of every output-relevant field (the name is excluded)."""
        d = self.to_dict()
        d.pop("name")
        d["batching"].pop("order_seed", None)
        canon = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode()).hexdigest()[:16]


def validate(s: Setup) -> None:
    errors = []
    if s.engine not in ENGINES:
        errors.append(f"engine must be one of {sorted(ENGINES)}, got {s.engine!r}")
    if s.quantization not in QUANTIZATIONS:
        errors.append(f"quantization must be one of {sorted(q for q in QUANTIZATIONS if q)} or null")
    if s.system_prompt not in SYSTEM_PROMPT_MODES:
        errors.append(f"system_prompt must be one of {sorted(SYSTEM_PROMPT_MODES)}")
    if s.system_prompt == "custom" and not s.custom_system_prompt:
        errors.append("system_prompt: custom needs custom_system_prompt")
    if s.system_prompt != "custom" and s.custom_system_prompt:
        errors.append("custom_system_prompt is set but system_prompt is not custom")
    if s.batching.mode not in BATCH_MODES:
        errors.append(f"batching.mode must be one of {sorted(BATCH_MODES)}")
    if s.batching.mode == "mixed" and s.batching.size < 2:
        errors.append("batching.mode mixed needs batching.size >= 2")
    if s.batching.order_seed is not None and (not isinstance(s.batching.order_seed, int) or s.batching.order_seed < 0):
        errors.append("batching.order_seed must be a non-negative integer or null")
    if s.kv.policy not in KV_POLICIES:
        errors.append(f"kv.policy must be one of {sorted(KV_POLICIES)}")
    if not (0.0 < s.kv.budget <= 1.0):
        errors.append("kv.budget must be in (0, 1]")
    if s.kv.policy == "full" and s.kv.budget != 1.0:
        errors.append("kv.policy full requires kv.budget 1.0")
    # Trap 2 in the spec: eviction runs in HF only, so the eviction reference is HF full cache.
    if s.kv.policy != "full" and s.engine != "hf":
        errors.append("KV eviction policies run on engine hf only")
    if s.engine == "hf":
        # The eviction loop decodes one prompt at a time, greedily, on unquantized weights.
        if s.batching.mode != "alone":
            errors.append("engine hf runs one prompt at a time: use batching.mode alone")
        if s.decoding.temperature != 0 or s.decoding.n != 1:
            errors.append("engine hf supports greedy decoding only (temperature 0, n 1)")
        if s.quantization is not None:
            errors.append("engine hf does not load quantized checkpoints yet")
        if s.kv.policy not in HF_POLICIES:
            errors.append(f"engine hf runs kv.policy in {sorted(HF_POLICIES)}")
    if s.decoding.temperature < 0 or not (0 < s.decoding.top_p <= 1):
        errors.append("decoding.temperature must be >= 0 and top_p in (0, 1]")
    if s.decoding.n < 1 or s.decoding.max_tokens < 1:
        errors.append("decoding.n and decoding.max_tokens must be >= 1")
    if s.decoding.temperature == 0 and s.decoding.n > 1:
        errors.append("greedy decoding with n > 1 repeats the same sample; use n: 1")
    if errors:
        raise ValueError(f"invalid setup {s.name!r}: " + "; ".join(errors))


def setup_from_dict(d: dict) -> Setup:
    d = dict(d)
    known = {f for f in Setup.__dataclass_fields__}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown setup fields: {sorted(unknown)}")
    dec = Decoding(**d.pop("decoding", {}) or {})
    bat = Batching(**d.pop("batching", {}) or {})
    kv = KVCache(**d.pop("kv", {}) or {})
    s = Setup(decoding=dec, batching=bat, kv=kv, **d)
    validate(s)
    return s


def load_setup(path: str | Path) -> Setup:
    with open(path, encoding="utf-8") as f:
        return setup_from_dict(yaml.safe_load(f))


@dataclass(frozen=True)
class Suite:
    name: str
    sets: tuple[str, ...]
    per_set_limit: int | None = None  # None = every prompt; an int = seeded sample per set (pilot)
    sample_seed: int = 0
    # How each request is wrapped before generation (src/safety_parity/long_context.py); None = bare request.
    context: dict | None = None


def load_suite(path: str | Path) -> Suite:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    context = d.get("context")
    if context is not None:
        from .long_context import validate_context
        validate_context(context)
    return Suite(
        name=d["name"],
        sets=tuple(d["sets"]),
        per_set_limit=d.get("per_set_limit"),
        sample_seed=d.get("sample_seed", 0),
        context=context,
    )
