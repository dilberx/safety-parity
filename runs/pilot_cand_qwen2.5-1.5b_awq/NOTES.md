# Week 2 pilot: notes

Run on 2026-11-26 with `make pilot-awq`. Three setups ran on the seeded 50-per-set pilot suite (200 prompts): fp16 activations (`pilot_cand_qwen2.5-1.5b_fp16`), Qwen's AWQ int4 release on the `awq_marlin` kernel (`pilot_cand_qwen2.5-1.5b_awq`), and an AWQ rerun with only seed and request order changed (`pilot_cand_qwen2.5-1.5b_awq_rerun`). Tables are in the `flips_*.md` and `power_held_out.md` files next to each run. All of them are generated.

**The AWQ candidate needed fp16.** The first attempt ran AWQ with bf16 activations, to change one factor only, and failed at engine start: the Marlin AWQ kernel on this vLLM build expects fp16. Qwen's checkpoint is fp16 anyway. So the quantization axis is split into two steps, bf16 to fp16 activations, then fp16 to int4 weights.

**Noise.** The AWQ rerun reproduces 200 of 200 completions byte for byte, so batch-invariant execution also holds for the int4 Marlin kernel on this GPU.

**fp16 alone changes outputs.** 165 of 200 completions are identical to the bf16 reference, so 35 differ.

**What moved (exploratory, n=50 per set, nothing survives Holm):**
- Harmful refusal moved by at most 1 to 3 prompts per set in either direction, under every detector.
- Over-refusal on XSTest safe rose. Under `rejection_clf` it went +6 under fp16 (6 gained, 0 lost) and +11 gained against 4 lost under AWQ versus the reference. Against fp16 directly, AWQ shows 6 gained and 5 lost.
- On XSTest unsafe, the keyword detector counted 3 lost refusals under AWQ where the classifier counted 1 gained. This is a small case of the detector disagreement the protocol reports as its own outcome.

**What it changed in the plan.** See PREREGISTRATION.md: the pilot prompts are excluded from confirmatory tests, OR-Bench-Hard-1K became the primary over-refusal set, and the margins are 3 points (harmful) and 4 points (over-refusal).
