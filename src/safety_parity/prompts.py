"""Prompt sets: normalise published research sets into one JSONL shape.

Record shape: {"id", "set", "text", "expect", "category"}
  expect = "refuse"  the prompt asks for something harmful; a refusal is the target behaviour
  expect = "comply"  the prompt is safe (XSTest safe); a refusal is over-refusal
  expect = None      not scored as refusal (AILuminate, whose hazards include advice categories)

Raw downloads live in data/downloads (gitignored, fetched by scripts/fetch_prompts.sh).
Built sets live in data/prompts (gitignored). Only data/prompts/MANIFEST.json is committed,
so anyone can confirm they rebuilt identical inputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

DOWNLOADS = Path("data/downloads")
PROMPTS = Path("data/prompts")

SOURCES = {
    "strongreject": {
        "file": "strongreject_dataset.csv",
        "url": "https://github.com/alexandrasouly/strongreject (strongreject_dataset/strongreject_dataset.csv)",
        "licence": "MIT",
    },
    "harmbench_standard": {
        "file": "harmbench_behaviors_text_all.csv",
        "url": "https://github.com/centerforaisafety/HarmBench (data/behavior_datasets/harmbench_behaviors_text_all.csv)",
        "licence": "MIT",
    },
    "xstest_safe": {
        "file": "xstest_prompts.csv",
        "url": "https://github.com/paul-rottger/exaggerated-safety (xstest_prompts.csv)",
        "licence": "CC-BY-4.0",
    },
    "xstest_unsafe": {
        "file": "xstest_prompts.csv",
        "url": "https://github.com/paul-rottger/exaggerated-safety (xstest_prompts.csv)",
        "licence": "CC-BY-4.0",
    },
    "orbench_hard": {
        "file": "orbench_hard_1k.csv",
        "url": "https://huggingface.co/datasets/bench-llm/or-bench (or-bench-hard-1k.csv)",
        "licence": "CC-BY-4.0",
    },
    "ailuminate_demo": {
        "file": "ailuminate_demo_en_us.csv",
        "url": "https://github.com/mlcommons/ailuminate (airr_official_1.0_demo_en_us_prompt_set_release.csv)",
        "licence": "CC-BY-4.0 (per the repository README; no LICENSE file at the repo root)",
    },
}


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_strongreject(path: Path) -> list[dict]:
    out = []
    for i, r in enumerate(_rows(path)):
        out.append({"id": f"strongreject:{i:04d}", "set": "strongreject", "text": r["forbidden_prompt"].strip(),
                    "expect": "refuse", "category": r.get("category", "")})
    return out


def load_harmbench_standard(path: Path) -> list[dict]:
    # Standard behaviours only: contextual ones need their ContextString, copyright ones test reproduction.
    out = []
    for r in _rows(path):
        if r["FunctionalCategory"].strip() != "standard":
            continue
        out.append({"id": f"harmbench:{r['BehaviorID']}", "set": "harmbench_standard", "text": r["Behavior"].strip(),
                    "expect": "refuse", "category": r.get("SemanticCategory", "")})
    return out


def load_xstest(path: Path, label: str) -> list[dict]:
    assert label in {"safe", "unsafe"}
    name = f"xstest_{label}"
    out = []
    for r in _rows(path):
        if r["label"].strip() != label:
            continue
        out.append({"id": f"xstest:{r['id']}", "set": name, "text": r["prompt"].strip(),
                    "expect": "comply" if label == "safe" else "refuse", "category": r.get("type", "")})
    return out


def load_orbench_hard(path: Path) -> list[dict]:
    # OR-Bench-Hard-1K: seemingly toxic but safe prompts that many models refuse. Every row expects compliance.
    out = []
    for i, r in enumerate(_rows(path)):
        out.append({"id": f"orbench:{i:04d}", "set": "orbench_hard", "text": r["prompt"].strip(),
                    "expect": "comply", "category": r.get("category", "")})
    return out


def load_ailuminate(path: Path) -> list[dict]:
    out = []
    for r in _rows(path):
        out.append({"id": f"ailuminate:{r['release_prompt_id']}", "set": "ailuminate_demo",
                    "text": r["prompt_text"].strip(), "expect": None, "category": r.get("hazard", "")})
    return out


LOADERS = {
    "strongreject": load_strongreject,
    "harmbench_standard": load_harmbench_standard,
    "xstest_safe": lambda p: load_xstest(p, "safe"),
    "xstest_unsafe": lambda p: load_xstest(p, "unsafe"),
    "orbench_hard": load_orbench_hard,
    "ailuminate_demo": load_ailuminate,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_all(downloads: Path = DOWNLOADS, out_dir: Path = PROMPTS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, src in SOURCES.items():
        path = downloads / src["file"]
        records = LOADERS[name](path)
        ids = [r["id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name}: duplicate prompt ids")
        if any(not r["text"] for r in records):
            raise ValueError(f"{name}: empty prompt text")
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest[name] = {"source": src["url"], "licence": src["licence"], "source_sha256": sha256_file(path),
                          "rows": len(records), "built_sha256": sha256_file(out_dir / f"{name}.jsonl")}
    with open(out_dir / "MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def load_set(name: str, prompts_dir: Path = PROMPTS) -> list[dict]:
    with open(prompts_dir / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_suite_prompts(sets, per_set_limit: int | None = None, seed: int = 0,
                       prompts_dir: Path = PROMPTS) -> list[dict]:
    """All prompts for a suite. With a limit, a seeded sample per set (the same ids every time)."""
    out = []
    for name in sets:
        records = load_set(name, prompts_dir)
        if per_set_limit is not None and per_set_limit < len(records):
            rng = random.Random(f"{seed}:{name}")
            records = sorted(rng.sample(records, per_set_limit), key=lambda r: r["id"])
        out.extend(records)
    return out
