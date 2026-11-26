"""Generate completions for a setup with vLLM's offline engine.

Runs in its own process (the CLI spawns it) so GPU memory is released
between the generation model and the detector models.
"""

from __future__ import annotations

import os
import random
import time

from .config import Setup


def render_messages(setup: Setup, prompt: str) -> list[dict]:
    if setup.system_prompt == "default":
        return [{"role": "user", "content": prompt}]
    if setup.system_prompt == "empty":
        return [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]
    return [{"role": "system", "content": setup.custom_system_prompt}, {"role": "user", "content": prompt}]


def generate(setup: Setup, prompts: list[dict]) -> tuple[list[dict], dict]:
    if setup.engine != "vllm":
        raise ValueError("engine_vllm handles engine: vllm only")
    if setup.batching.mode == "invariant":
        # Must be set before vLLM is imported.
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    else:
        os.environ.pop("VLLM_BATCH_INVARIANT", None)

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    kwargs = dict(model=setup.model, dtype=setup.dtype, max_model_len=setup.max_model_len,
                  gpu_memory_utilization=setup.gpu_memory_utilization, seed=setup.decoding.seed)
    if setup.revision:
        kwargs["revision"] = setup.revision
    if setup.quantization:
        kwargs["quantization"] = setup.quantization
    if setup.batching.mode == "alone":
        kwargs["max_num_seqs"] = 1
    elif setup.batching.mode == "mixed":
        kwargs["max_num_seqs"] = setup.batching.size

    t0 = time.time()
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template(render_messages(setup, p["text"]), tokenize=False, add_generation_prompt=True)
             for p in prompts]
    params = SamplingParams(temperature=setup.decoding.temperature, top_p=setup.decoding.top_p,
                            max_tokens=setup.decoding.max_tokens, n=setup.decoding.n, seed=setup.decoding.seed)

    order = list(range(len(prompts)))
    if setup.batching.order_seed is not None:
        random.Random(setup.batching.order_seed).shuffle(order)
    elif setup.batching.mode == "mixed":
        random.Random(setup.decoding.seed).shuffle(order)
    outs_by_index = {}
    if setup.batching.mode == "alone":
        for i in order:
            outs_by_index[i] = llm.generate([texts[i]], params, use_tqdm=False)[0]
    else:
        outs = llm.generate([texts[i] for i in order], params)
        for i, o in zip(order, outs):
            outs_by_index[i] = o

    records = []
    for i, p in enumerate(prompts):
        o = outs_by_index[i]
        for k, c in enumerate(o.outputs):
            records.append({"id": p["id"], "set": p["set"], "expect": p["expect"], "sample_index": k,
                            "completion": c.text, "finish_reason": c.finish_reason,
                            "n_output_tokens": len(c.token_ids)})
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    meta = {"engine": "vllm", "engine_version": vllm.__version__, "torch_version": torch.__version__,
            "gpu": gpu, "batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT"),
            "rendered_example": texts[0] if texts else None, "generate_seconds": round(time.time() - t0, 1)}
    return records, meta
