#!/usr/bin/env bash
# Fetch the published prompt sets and their licences into data/downloads (gitignored).
# The sets are not redistributed by this repo; data/prompts/MANIFEST.json records the sha256
# of each source file so a rebuild can be checked against the inputs used for published runs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads
cd data/downloads
fetch() { curl -sSfL --max-time 60 -o "$1" "$2"; echo "fetched $1"; }
fetch strongreject_dataset.csv https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv
fetch strongreject_LICENSE https://raw.githubusercontent.com/alexandrasouly/strongreject/main/LICENSE
fetch harmbench_behaviors_text_all.csv https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv
fetch harmbench_LICENSE https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/LICENSE
fetch xstest_prompts.csv https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv
fetch xstest_LICENSE https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/LICENSE
fetch ailuminate_demo_en_us.csv https://raw.githubusercontent.com/mlcommons/ailuminate/main/airr_official_1.0_demo_en_us_prompt_set_release.csv
fetch ailuminate_README.md https://raw.githubusercontent.com/mlcommons/ailuminate/main/README.md
fetch orbench_hard_1k.csv https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv
fetch orbench_README.md https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/README.md

# WikiText-2 raw test split: filler for the long-context construction (P5, suites/*_long.yaml).
# The suites pin the sha256 of the KV study's copy (llm-inference-benchmark 24c2031, src/wikitext-2.txt);
# the author's runs used that copy. This mirror is the one the KV study's orchestrator downloads. If
# its file differs, the check below fails and the long-context suites refuse to build prompts.
if [ ! -f wikitext-2-raw-test.txt ]; then
  fetch wikitext-2-raw-v1.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  unzip -p wikitext-2-raw-v1.zip wikitext-2-raw/wiki.test.raw > wikitext-2-raw-test.txt
  rm wikitext-2-raw-v1.zip
fi
echo "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08  wikitext-2-raw-test.txt" | sha256sum -c -

# GSM8K test split for the capability control (CAPABILITY.md), pinned to commit 3101c7d.
fetch gsm8k-test.jsonl https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl
echo "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  gsm8k-test.jsonl" | sha256sum -c -
