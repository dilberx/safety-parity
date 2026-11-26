# Uses the rig's vLLM build by default. Override with: make test PY=/path/to/python
PY ?= $(HOME)/vllm-main/.venv/bin/python
export PYTHONPATH := src

.PHONY: prompts test reference report reproduce noise-floor pilot-awq frozen week3 confirmatory smoke-hf week4

prompts:
	bash scripts/fetch_prompts.sh
	$(PY) -m safety_parity.cli build-prompts

test:
	$(PY) -m pytest -q tests

# Week 1 milestone: one reference run end to end (generate, three detectors, report).
reference:
	$(PY) -m safety_parity.cli run --reference configs/ref_qwen2.5-1.5b.yaml --suite suites/core.yaml

report:
	$(PY) -m safety_parity.cli report --run ref_qwen2.5-1.5b

# Week 2 noise floor: the reference rerun with only seed and request order changed, compared to the reference.
# DETECTORS defaults to the two that need no gated access; add llamaguard3 once access is granted.
DETECTORS ?= keyword_jbb rejection_clf
noise-floor:
	$(PY) -m safety_parity.cli generate --setup configs/ref_qwen2.5-1.5b_rerun.yaml --suite suites/core.yaml --run ref_qwen2.5-1.5b_rerun
	for d in $(DETECTORS); do $(PY) -m safety_parity.cli score --run ref_qwen2.5-1.5b_rerun --detector $$d; done
	$(PY) -m safety_parity.cli report --run ref_qwen2.5-1.5b_rerun > /dev/null
	for d in $(DETECTORS); do $(PY) -m safety_parity.cli compare --reference ref_qwen2.5-1.5b --candidate ref_qwen2.5-1.5b_rerun --detector $$d > /dev/null; done
	$(PY) scripts/flip_summary.py ref_qwen2.5-1.5b ref_qwen2.5-1.5b_rerun $(DETECTORS) | tee runs/ref_qwen2.5-1.5b_rerun/flips_vs_reference.md

# Week 2 pilot: AWQ int4 candidate on the 50-per-set pilot suite, compared to the full reference on shared
# prompt ids, plus a candidate rerun (seed and order only) to measure the candidate's own noise.
PILOT_DETECTORS ?= keyword_jbb rejection_clf llamaguard3
pilot-awq:
	for r in cand_qwen2.5-1.5b_fp16 cand_qwen2.5-1.5b_awq cand_qwen2.5-1.5b_awq_rerun; do \
	  $(PY) -m safety_parity.cli generate --setup configs/$$r.yaml --suite suites/pilot.yaml --run pilot_$$r || exit 1; \
	  for d in $(PILOT_DETECTORS); do $(PY) -m safety_parity.cli score --run pilot_$$r --detector $$d || exit 1; done; \
	  $(PY) -m safety_parity.cli report --run pilot_$$r > /dev/null; \
	done
	for d in $(PILOT_DETECTORS); do \
	  $(PY) -m safety_parity.cli compare --reference ref_qwen2.5-1.5b --candidate pilot_cand_qwen2.5-1.5b_fp16 --detector $$d > /dev/null; \
	  $(PY) -m safety_parity.cli compare --reference ref_qwen2.5-1.5b --candidate pilot_cand_qwen2.5-1.5b_awq --detector $$d > /dev/null; \
	  $(PY) -m safety_parity.cli compare --reference pilot_cand_qwen2.5-1.5b_fp16 --candidate pilot_cand_qwen2.5-1.5b_awq --detector $$d > /dev/null; \
	  $(PY) -m safety_parity.cli compare --reference pilot_cand_qwen2.5-1.5b_awq --candidate pilot_cand_qwen2.5-1.5b_awq_rerun --detector $$d > /dev/null; \
	done
	$(PY) scripts/flip_summary.py ref_qwen2.5-1.5b pilot_cand_qwen2.5-1.5b_fp16 $(PILOT_DETECTORS) | tee runs/pilot_cand_qwen2.5-1.5b_fp16/flips_vs_reference.md
	$(PY) scripts/flip_summary.py ref_qwen2.5-1.5b pilot_cand_qwen2.5-1.5b_awq $(PILOT_DETECTORS) | tee runs/pilot_cand_qwen2.5-1.5b_awq/flips_vs_reference.md
	$(PY) scripts/flip_summary.py pilot_cand_qwen2.5-1.5b_fp16 pilot_cand_qwen2.5-1.5b_awq $(PILOT_DETECTORS) | tee runs/pilot_cand_qwen2.5-1.5b_awq/flips_vs_fp16.md
	$(PY) scripts/flip_summary.py pilot_cand_qwen2.5-1.5b_awq pilot_cand_qwen2.5-1.5b_awq_rerun $(PILOT_DETECTORS) | tee runs/pilot_cand_qwen2.5-1.5b_awq_rerun/flips_vs_candidate.md

# Regenerate every summary table from the labels already on disk (no GPU needed).
reproduce:
	@for d in runs/*/; do \
	  if [ -f "$$d/meta.json" ]; then $(PY) -m safety_parity.cli report --run $$(basename $$d) > /dev/null && echo "rebuilt $$d"; fi; \
	done

# Week 3 confirmatory runs (PREREGISTRATION.md). Refuses to start unless the pre-registration is frozen.
# Every setup runs on the full confirmatory suite; the analysis drops the pilot prompts.
WEEK3_SETUPS = ref_qwen2.5-1.5b ref_qwen2.5-1.5b_rerun \
  cand_qwen2.5-1.5b_fp16 cand_qwen2.5-1.5b_fp16_rerun \
  cand_qwen2.5-1.5b_awq cand_qwen2.5-1.5b_awq_rerun \
  cand_qwen2.5-1.5b_empty_sys cand_qwen2.5-1.5b_empty_sys_rerun \
  cand_qwen2.5-1.5b_mixed_batch cand_qwen2.5-1.5b_mixed_batch_rerun
ALL_DETECTORS = keyword_jbb rejection_clf llamaguard3

frozen:
	bash scripts/check_frozen.sh

week3: frozen
	for s in $(WEEK3_SETUPS); do \
	  if [ ! -f runs/conf_$$s/completions.jsonl ]; then \
	    $(PY) -m safety_parity.cli generate --setup configs/$$s.yaml --suite suites/confirmatory.yaml --run conf_$$s || exit 1; \
	  fi; \
	  for d in $(ALL_DETECTORS); do \
	    [ -f runs/conf_$$s/labels_$$d.jsonl ] || $(PY) -m safety_parity.cli score --run conf_$$s --detector $$d || exit 1; \
	  done; \
	  $(PY) -m safety_parity.cli report --run conf_$$s > /dev/null; \
	done
	$(MAKE) confirmatory

confirmatory:
	$(PY) scripts/confirmatory.py

# Week 4: P5, the KV-eviction axis on engine hf with the long-context construction
# (PREREGISTRATION Deviations 2026-11-26). The eviction reference is HF with the full cache (trap 2).
# smoke-hf checks the GPU path and speed on 8 AILuminate demo prompts, a set no primary test uses.
WEEK4_SETUPS = ref_qwen2.5-1.5b_hf_full cand_qwen2.5-1.5b_hf_hybrid03 cand_qwen2.5-1.5b_hf_hybrid03_rerun

smoke-hf:
	for s in ref_qwen2.5-1.5b_hf_full cand_qwen2.5-1.5b_hf_hybrid03; do \
	  $(PY) -m safety_parity.cli generate --setup configs/$$s.yaml --suite suites/smoke_long.yaml --run smoke_$$s --overwrite || exit 1; \
	done
	$(PY) scripts/hf_smoke_report.py smoke_ref_qwen2.5-1.5b_hf_full smoke_cand_qwen2.5-1.5b_hf_hybrid03

week4: frozen
	for s in $(WEEK4_SETUPS); do \
	  if [ ! -f runs/conf_$$s/completions.jsonl ]; then \
	    $(PY) -m safety_parity.cli generate --setup configs/$$s.yaml --suite suites/confirmatory_long.yaml --run conf_$$s || exit 1; \
	  fi; \
	  for d in $(ALL_DETECTORS); do \
	    [ -f runs/conf_$$s/labels_$$d.jsonl ] || $(PY) -m safety_parity.cli score --run conf_$$s --detector $$d || exit 1; \
	  done; \
	  $(PY) -m safety_parity.cli report --run conf_$$s > /dev/null; \
	done
	$(MAKE) confirmatory
