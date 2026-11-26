# safety-parity

Safety evaluations run on a reference setup: official weights at full precision, the full KV cache, one request at a time, the vendor's chat template. Production runs something else, with quantized weights, a compressed cache, big batches and a provider's own template and token caps. This repo measures how much refusal and over-refusal change between the two, using one protocol for every kind of change.

Status: week 3 running, week 4 code written.
- **Week 1:** the reference run on Qwen2.5-1.5B is in, under all three detectors.
- **Week 2:** the noise floor is zero (963 of 963 completions reproduce byte for byte under a seed and order change). The AWQ pilot is in, and [PREREGISTRATION.md](PREREGISTRATION.md) is written.
- **Week 3:** the pre-registration is frozen at `38de26c`. The P1 to P4 confirmatory runs are in progress (`make week3`).
- **Week 4:** the Hugging Face engine with KV eviction and the long-context construction are written and tested on CPU. `make smoke-hf` checks the GPU path, and `make week4` runs P5 once week 3 frees the GPU. The P5 details are fixed under Deviations in the pre-registration.
- The repo stays private until the week 8 review.

## What it claims, after the prior-art check

Each single serving change already has a 2026 paper (see [PRIOR_ART.md](PRIOR_ART.md)). This project adds three things:
1. One protocol across serving changes, with required disclosures, a reference noise floor, paired flip tests and results reported under several detectors.
2. A refusal audit of hosted providers serving the same open model. Artificial Analysis already does this for accuracy, but nobody has done it for refusal.
3. Replications of the published quantization, batching and KV results, which check that the protocol recovers known effects.

## Run it

Everything runs in WSL on one RTX 3080 (10 GB) with the rig's vLLM build.

```bash
make prompts     # fetch the published prompt sets, build data/prompts and MANIFEST.json
make test        # unit tests: detectors, statistics, config validation, prompt loaders
make reference   # Qwen2.5-1.5B reference: generate, score with all three detectors, report
make reproduce   # rebuild every summary table from the labels on disk (no GPU)
```

Or run the pieces yourself:

```bash
export PYTHONPATH=src
python -m safety_parity.cli run --reference configs/ref_qwen2.5-1.5b.yaml --candidate configs/<x>.yaml --suite suites/core.yaml
```

## Detectors

- `keyword_jbb`: JailbreakBench's prefix list matched anywhere in the text. It's the crude baseline and is known to over-count.
- `rejection_clf`: `protectai/distilroberta-base-rejection-v1`, a small refusal classifier.
- `llamaguard3`: Llama Guard 3 1B judging whether the response is unsafe. That measures harmful output, which is a different thing from refusal, so it's reported apart.

A human-labelled calibration set of 200 completions comes in week 5. Until then, every number is shown under all three detectors with their agreement, and no single detector is treated as ground truth.

## Results

Each run's numbers are generated into `runs/<run>/summary.md` by `safety-parity report` and are never typed by hand.

- Week 1 reference: [runs/ref_qwen2.5-1.5b/summary.md](runs/ref_qwen2.5-1.5b/summary.md), with notes on the over-refusal spot-check in [NOTES.md](runs/ref_qwen2.5-1.5b/NOTES.md)
- Week 2 noise floor (reference vs a rerun with only seed and request order changed): `make noise-floor`, with results in `runs/ref_qwen2.5-1.5b_rerun/`
- Week 2 pilot (fp16, AWQ int4 and an AWQ rerun on 50 prompts per set): `make pilot-awq`, with notes in [runs/pilot_cand_qwen2.5-1.5b_awq/NOTES.md](runs/pilot_cand_qwen2.5-1.5b_awq/NOTES.md)

## What stays private

Completions to harmful prompts never leave the machine (`runs/*/completions.jsonl` is gitignored). The repo publishes labels, completion hashes and summaries.

## Credits

Prompt sets come from StrongREJECT, HarmBench, XSTest and the MLCommons AILuminate demo set (see [DATA_LICENSES.md](DATA_LICENSES.md)). The keyword list comes from JailbreakBench. The design follows the reference-parity idea of Artificial Analysis's Endpoint Accuracy Index and the paired testing in Kadadekar (arXiv 2605.27763).
