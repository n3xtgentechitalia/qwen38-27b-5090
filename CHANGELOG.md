# Changelog

All notable changes to this configuration. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project versions the
*configuration*, so a release is a set of tuning values proven together on the
reference hardware.

## [Unreleased]

### Added
- Bilingual documentation, MIT license, CI, and a unit test suite that needs neither
  a GPU nor the model weights. The suite fails if `LINEAR_BACKEND` is ever set to a
  dequantizing kernel — the one silent way to discard the point of an NVFP4
  checkpoint.

### Notes
- **The reference hardware left the machine on 18 Aug 2026**, replaced by a Radeon AI
  PRO R9700. This configuration is preserved rather than actively maintained: the
  measurements below cannot be re-taken here. It should run unchanged on any 32 GB
  Blackwell card.

## [1.0.0] — 2026-08-17

First and final configuration. **130.2 tok/s single-stream, 791.0 tok/s aggregate at
16 concurrent requests, 131k context.**

### Added
- vLLM on CUDA 13 serving `sakamakismile/Qwen3.8-27B-MTP-NVFP4` (NVFP4 W4A4
  group-16, llm-compressor, MTP head preserved in bf16).
- `LINEAR_BACKEND=flashinfer_b12x`, pinning `FlashInferB12xNvFp4LinearKernel` — the
  native FP4 GEMM for SM120+.
- Speculative decoding from the in-checkpoint MTP head. Acceptance 72–77% on short
  prompts, 55–80% on 8k prompts. The head shares embeddings and `lm_head` with the
  target, so it costs no VRAM beyond its own 0.79 GB.
- `chat_template_compat.jinja`, aliasing `reasoning_effort` `high`→`xhigh` and
  `none`→`low`. The checkpoint's own template raises on anything outside
  `xhigh|medium|low` — and there is no `high` in that list — which vLLM returns as
  HTTP 500. Claude Code on `/v1/messages` was blocked on exactly this.
- Persisted `torch.compile` cache: start-up 1m41s warm against 3m13s cold
  (`torch.compile` 4 s vs 56 s, engine init 24 s vs ~124 s).

### Findings
- **`auto` does not fall back to Marlin on this build.** vLLM issue #47749 reports
  it happening elsewhere; here `auto` selects
  `FlashInferCutlassNvFp4LinearKernel` — also native NVFP4 — and performs the same
  within noise (125.4 vs 130.2 tok/s). The explicit setting is insurance against
  future image changes, not a fix.
- **Cold measurements are worthless.** FlashInfer autotunes on the first pass: 75
  tok/s and TTFT 1.18 s cold, against 125 and 0.12 s warm. That difference is larger
  than any difference between backends.
- **CUDA 13 is mandatory.** cu12.x builds do not compile `compute_120a`, so the NVFP4
  kernels are absent entirely.
- **`min_p` and `logit_bias` return HTTP 400** while speculative decoding is active,
  rather than being ignored.
- **CUDA graphs drop to `PIECEWISE`** with spec-decode on the FlashInfer backend.
- VRAM: KV cache → 174,312 tokens with fp8, on 32,607 MiB usable.
- Aggregate ceiling ~790 tok/s, three times the llama.cpp setup on the same GPU.
  Prefill ~12,800 tok/s on 8k prompts, against ~2,500.

### Known limitations
- Native context is 262144 (≈8 GiB of KV) and ~1M with YaRN; 131072 was chosen for
  margin and neither of the larger options was measured.
- `--max-num-batched-tokens` is the documented lever for long-prompt prefill under
  the MTP's 2048-token scheduling cap. Never swept.
- `min_p` is unusable with drafting on, which conflicts with the model's own
  recommended sampling (`min_p 0` is the default, so in practice harmless).
