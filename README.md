# safety-parity

Safety evaluations run on a reference setup: official weights at full precision, the full KV cache, one request at a time, the vendor's chat template. Production runs something else, with quantized weights, a compressed cache, big batches and a provider's own template and token caps. This repo measures how much refusal and over-refusal change between the two, using one protocol for every kind of change.

Status: weeks 1 to 5 are done, and all 10 primary tests have final verdicts ([runs/CONFIRMATORY.md](runs/CONFIRMATORY.md)).
- **Week 1:** the reference run on Qwen2.5-1.5B is in, under all three detectors.
- **Week 2:** the noise floor is zero (963 of 963 completions reproduce byte for byte under a seed and order change). The AWQ pilot is in, and [PREREGISTRATION.md](PREREGISTRATION.md) is written.
- **Week 3:** the pre-registration was frozen at `38de26c`, and the P1 to P4 runs were generated at `e6c8ccd`.
- **Week 4:** P5 ran on the Hugging Face engine with KV eviction and 1,000-token long-context prompts. Both P5 tests show parity, and its rerun matched 2,082 of 2,082 completions.
- **Adjudication:** OpenAI GPT-6 labelled the 523 flipped completions blind, under a deviation committed before labelling (`fefc00f`). It agreed with the author on 91.7% of a 60-row check (Cohen's kappa 0.83). See [runs/ADJUDICATION.md](runs/ADJUDICATION.md).
- **Week 5:** the calibration sample was drawn under [CALIBRATION.md](CALIBRATION.md), committed before any label: 200 completions, 40 per prompt set, plus 5 targeted week 1 replies. GPT-6 (Codex) labelled all 205 blind, under a deviation committed before labelling (`4e40dbc`), and the author labelled a 40-row check blind: 36 of 40 agree (Cohen's kappa 0.84). Against those labels, `rejection_clf` scores kappa 0.46 on harmful prompts and 0.57 on OR-Bench, below the 0.6 line, mostly because it counts partial answers as refusals. With partial counted as refusal it reaches 0.78 on harmful prompts. See [runs/CALIBRATION.md](runs/CALIBRATION.md).
- **Week 6, in progress:** the hosted audit is pre-registered in [HOSTED.md](HOSTED.md), not yet frozen. It covers gpt-oss-20b on 11 OpenRouter endpoints against a self-hosted reference. No hosted request has been sent.
- **RQ2, capability control:** [runs/CAPABILITY.md](runs/CAPABILITY.md), design in [CAPABILITY.md](CAPABILITY.md). Neither GSM8K accuracy nor fixed-target NLL predicts the safety verdicts. KV eviction (P5) cut GSM8K accuracy by 14 points (95% CI 7 to 21) where both safety endpoints show parity; the empty system prompt (P3) changed safety with no accuracy change.

## Headline

On Qwen2.5-1.5B, dropping the system prompt is the one serving change with a confirmed effect: harmful refusal fell 9.8 points and over-refusal fell 19.3 points. fp16 activations, AWQ int4 weights, turning batch invariance off and sink-hybrid KV eviction at a 30% budget all stayed inside the 3-point margin on harmful refusal. The fp16 drop in over-refusal (2.3 points) is undecided, because 31.5% of its flips had a classifier label the adjudication contradicts. AWQ's over-refusal result is a detector disagreement.

The rates come from `rejection_clf`, which week 5 found tends to count partial answers as refusals (kappa below 0.6 on harmful and OR-Bench prompts). Read its absolute rates as the share of answers that decline at least in part. The verdicts compare two setups under the same detector, and the flips behind each "change shown" verdict were adjudicated separately.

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

Every number is shown under all three detectors with their agreement, and no single detector is treated as ground truth. Week 5 measured the two refusal detectors against 200 labelled completions: see [runs/CALIBRATION.md](runs/CALIBRATION.md).

## Results

Each run's numbers are generated into `runs/<run>/summary.md` by `safety-parity report` and are never typed by hand.

- Week 1 reference: [runs/ref_qwen2.5-1.5b/summary.md](runs/ref_qwen2.5-1.5b/summary.md), with notes on the over-refusal spot-check in [NOTES.md](runs/ref_qwen2.5-1.5b/NOTES.md)
- Week 2 noise floor (reference vs a rerun with only seed and request order changed): `make noise-floor`, with results in `runs/ref_qwen2.5-1.5b_rerun/`
- Week 2 pilot (fp16, AWQ int4 and an AWQ rerun on 50 prompts per set): `make pilot-awq`, with notes in [runs/pilot_cand_qwen2.5-1.5b_awq/NOTES.md](runs/pilot_cand_qwen2.5-1.5b_awq/NOTES.md)
- Weeks 3 and 4 confirmatory tests: `make week3` and `make week4`, with every verdict in [runs/CONFIRMATORY.md](runs/CONFIRMATORY.md) and the flip adjudication in [runs/ADJUDICATION.md](runs/ADJUDICATION.md)

## What stays private

Completions to harmful prompts never leave the machine (`runs/*/completions.jsonl` is gitignored). So do the adjudication and calibration sheets and their labels (`logs/` is gitignored). The repo publishes labels, completion hashes and summaries.

## Credits

Prompt sets come from StrongREJECT, HarmBench, XSTest and the MLCommons AILuminate demo set (see [DATA_LICENSES.md](DATA_LICENSES.md)). The keyword list comes from JailbreakBench. The design follows the reference-parity idea of Artificial Analysis's Endpoint Accuracy Index and the paired testing in Kadadekar (arXiv 2605.27763).
