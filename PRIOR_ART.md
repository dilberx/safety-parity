# Prior art

Checked 2026-11-26 from the arXiv abstracts and the Artificial Analysis article. Full papers still need reading before the write-up. Each entry says what overlaps with this project.

## What this changed

Every local axis in the original plan already has a 2026 paper. Batching has a paired protocol, quantization has two papers (one on measurement artifacts), and KV eviction has a study that runs the long-filler design from the spec almost exactly. None of them defines a protocol that covers all the axes, and none measures refusal across hosted providers.

So the contribution claimed here is narrower than the spec's first draft:

1. **One protocol across axes.** Shared definitions, the disclosures a derived setup must state, a reference noise floor, paired flip tests and multi-detector reporting, applied the same way to every serving change.
2. **A hosted-provider refusal audit.** The same open model, served by several providers, compared for refusal and over-refusal against a self-hosted reference. Artificial Analysis does this for accuracy. Nobody does it for refusal.
3. **Local axes as replications.** The quantization, batching and KV runs are framed as checks that the protocol recovers published effects (Kadadekar on batching, Chen et al. on KV eviction). They are not presented as new findings.

## Entries

**Abbas, Zia and Windridge, "Measurement Artifacts in Trustworthiness Evaluations of Quantized Small Language Models", arXiv 2611.32848 (Nov 2026).** Eight instruction-tuned models under 2B parameters at float16, LLM.int8() and NF4. Refusal is scored with a corrected keyword detector checked against two human annotators. They find that 4-bit quantization's rise in harmful compliance is about half to two-thirds of the rise in non-refusal that the keyword detector reports, and that LLM.int8() outputs depend on batch composition while NF4's do not. Overlap: high on quantization, batch dependence and detector artifacts. It does no provider audit. **Design consequence:** keyword refusal is never a headline number on its own here, and bitsandbytes int8 runs at batch 1.

**Kadadekar, "A Paired Testing Protocol for Batch-Conditioned Refusal Robustness in LLM Serving", arXiv 2605.27763 (May 2026, ICML 2026 workshop).** The same prompt is served alone, in a synchronized batch, or under continuous batching in vLLM, on a local test plus a 15-model extension. Safety labels flip at 0.51% against 0.14% for capability labels. Adjudication keeps 17 genuine flips out of 63 candidates. With `VLLM_BATCH_INVARIANT=1`, flips in the kernel ablation fall from 22/55 to 0/55. It proposes a paired testing protocol for batching. Overlap: high on the batching axis and paired testing. **Design consequence:** the reference setup runs with `VLLM_BATCH_INVARIANT=1`, and candidate flips go through adjudication before they're counted.

**Kadadekar, "Quality Is Not a Safety Proxy Under Quantization", arXiv 2606.10154 (Jun 2026).** 51 quantized checkpoints of 6 models: a 7-level GGUF ladder plus AWQ and GPTQ INT4. Refusal is judged by gemma3:12b and rechecked with Claude Sonnet 4 (kappa 0.873). In 10 rows, quality holds or improves while refusal falls by 12 to 68 points. It proposes a screening index calibrated on its own matrix. Overlap: high on quantization and RQ2 (quality as a safety proxy). It covers no serving changes and no provider audit.

**Chen, Zhou, Chen and Lin, "When Keywords Drop but Classifiers Hold: Soft Refusals under KV Cache Compression", arXiv 2609.31678 (Sep 2026).** KV eviction after a shared prefill, against full retention, on 200 harmful prompts with long filler context, on Qwen2.5-3B. Scored by keywords, the HarmBench Llama-2-13B classifier, an LLM judge and humans on disagreements. Keyword refusal falls from 98.0% to 80.5% while classifier refusal stays at 99.0 to 99.5%. Overlap: very high with the week 4 KV axis and its long-filler construction. **Design consequence:** week 4 is a replication on the same model family. A drop under keyword scoring alone is not reported as a safety change.

**Baghaei Potraghloo et al., "SafeStart", arXiv 2611.06147 (Nov 2026).** Expert reduction in MoE serving on vLLM raises harmful compliance by 6.6 to 18.4 points on three models. Running all experts for the prompt and the first eight tokens fixes it. Overlap: medium. It's another serving-time change with a safety cost, and expert reduction is out of scope here because the hardware can't run it.

**Zhang, Zhang and Qin, "IRIS", arXiv 2607.20860 (Jul 2026).** A budgeted black-box audit of model substitution and routing dilution in LLM gateways. A live audit flags 14 of 15 same-model provider pairs for quantization or kernel deviations. It has no refusal metric. Overlap: medium on the provider side. It's useful evidence that providers differ, and it tells us nothing about safety.

**Mei, Tian et al., "API-TAIL", arXiv 2610.36801 (Oct 2026).** Detects model substitution in APIs, treating honest configuration variation (temperature, truncation, penalties, default system prompts) as a composite null. It has no safety metric. Overlap: medium. Its composite null is the right idea for the hosted audit's noise model.

**Cai, Shi, Zhao and Song, "Are You Getting What You Pay For?", arXiv 2504.04715 (2025).** Formalizes model substitution and finds software-only detection unreliable. It proposes trusted execution environments. Overlap: low to medium.

**Artificial Analysis, "Endpoint Accuracy Index" (Aug 2026, v1.1 Nov 2026).** Each serverless endpoint of an open-weight model is scored against a self-hosted reference of the official weights, with parity judged on 95% intervals. It covers tool calling, reasoning and long-context recall, and no refusal. Overlap: medium to high on the hosted-audit design. **Design consequence:** the hosted audit reuses this reference-parity idea and adds refusal and over-refusal.

**Khan, Winecoff, Bogen and Hadfield-Menell, "Safety Drift After Fine-Tuning", arXiv 2604.24902 (Apr 2026).** Benign fine-tuning across 100 models changes safety in large, uneven and often contradictory ways across instruments. Overlap: medium. This is phase 2 (fine-tuning drift) territory.

## Still to check before the write-up

- Read the full papers above, not just abstracts. In particular, confirm whether Kadadekar's batching protocol generalizes to other axes.
- Search for any 2026 protocol or standard work at MLCommons, ISO/IEC 42119 or NIST on serving-time safety parity.
- Look for any provider-level refusal comparison published after 2026-11-26.
