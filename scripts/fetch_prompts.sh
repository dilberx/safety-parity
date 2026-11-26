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
