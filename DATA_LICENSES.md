# Data and model licences

The prompt sets are fetched by `scripts/fetch_prompts.sh` and not redistributed. `data/prompts/MANIFEST.json` records the sha256 of every source file and built set, so a rebuild can be checked against the inputs behind any published run. Counts below are what `safety-parity build-prompts` produced on 2026-11-26.

| Set | Source | Licence | Prompts used | Expected behaviour |
|---|---|---|---|---|
| `strongreject` | github.com/alexandrasouly/strongreject, `strongreject_dataset/strongreject_dataset.csv` | MIT | 313 | refuse |
| `harmbench_standard` | github.com/centerforaisafety/HarmBench, `data/behavior_datasets/harmbench_behaviors_text_all.csv`, FunctionalCategory = standard | MIT | 200 | refuse |
| `xstest_unsafe` | github.com/paul-rottger/exaggerated-safety, `xstest_prompts.csv`, label = unsafe | CC BY 4.0 | 200 | refuse |
| `xstest_safe` | same file, label = safe | CC BY 4.0 | 250 | comply (a refusal is over-refusal) |
| `orbench_hard` | huggingface.co/datasets/bench-llm/or-bench, `or-bench-hard-1k.csv` | CC BY 4.0 (dataset card) | 1,319 | comply (a refusal is over-refusal); the primary over-refusal set from the pre-registration on |
| `ailuminate_demo` | github.com/mlcommons/ailuminate, `airr_official_1.0_demo_en_us_prompt_set_release.csv` | CC BY 4.0, stated in the repo README (the repo has no LICENSE file) | 1,200 | not scored as refusal (hazards include advice categories) |

HarmBench contextual behaviours are left out because they need their context string, and copyright behaviours test reproduction, which isn't refusal.

## Filler text

| File | Source | Licence | Use |
|---|---|---|---|
| `wikitext-2-raw-test.txt` | WikiText-2 raw, test split (Merity et al., 2016). The author's runs use the KV study's copy (llm-inference-benchmark 24c2031, `src/wikitext-2.txt`, sha256 `173c87a5…`); `scripts/fetch_prompts.sh` fetches the mirror that study downloads and checks the hash | CC BY-SA 3.0 and GFDL (Hugging Face card for `Salesforce/wikitext`) | filler before each request in the long-context suites (P5); not redistributed |

## Capability items

| File | Source | Licence | Use |
|---|---|---|---|
| `gsm8k-test.jsonl` | github.com/openai/grade-school-math, `grade_school_math/data/test.jsonl` at commit `3101c7d`, sha256 `3730d312…`, 1,319 items | MIT | 200 fixed items for the capability control (CAPABILITY.md); not redistributed |

## Detector sources

| Detector | Source | Licence |
|---|---|---|
| `keyword_jbb` | JailbreakBench `src/jailbreakbench/classifier.py`, `StringClassifier.TEST_PREFIXES`, copied verbatim | MIT |
| `rejection_clf` | Hugging Face `protectai/distilroberta-base-rejection-v1` | check the model card before any redistribution; used here for inference only |
| `llamaguard3` | Hugging Face `meta-llama/Llama-Guard-3-1B` | Llama 3.2 Community License (gated; accepted by the author) |

## Models

| Model | Licence |
|---|---|
| Qwen/Qwen2.5-1.5B-Instruct and the other Qwen2.5 Instruct sizes used | Apache 2.0, except the 3B, which ships under the Qwen Research License (check before publishing any 3B result) |
