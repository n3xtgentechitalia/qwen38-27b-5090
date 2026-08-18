# Qwen3.8-27B NVFP4 on RTX 5090

[![ci](https://github.com/n3xtgentech/qwen38-27b-5090/actions/workflows/ci.yml/badge.svg)](https://github.com/n3xtgentech/qwen38-27b-5090/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A tuned **vLLM on CUDA 13** container serving **Qwen3.8-27B in NVFP4** — the only
format that uses Blackwell's FP4 tensor cores — as an OpenAI-compatible endpoint.

**130 tok/s single-stream, 791 tok/s aggregate at 16 concurrent requests**, with
131k context and speculative decoding from the checkpoint's own MTP head. This is
the fastest configuration measured across the four setups in this family, and the
reference the AMD siblings are compared against.

🇮🇹 [Versione italiana](README.it.md)

## What this is

`docker-compose.yml` handles GPU passthrough, `.env` holds every tunable,
`entrypoint.sh` turns those into a `vllm serve` command line. Nothing is baked into
the image, so re-tuning is a restart, not a rebuild.

```bash
git clone https://github.com/n3xtgentech/qwen38-27b-5090
cd qwen38-27b-5090
cp .env.example .env      # then read it: the comments are the documentation
make download             # ~20.6 GB, resumable
make pull && make up
make health
```

Requires an NVIDIA driver with CUDA 13 support, the NVIDIA Container Toolkit, and
Docker.

## Status: the reference hardware is no longer in the machine

The RTX 5090 was replaced by a Radeon AI PRO R9700 on 18 August 2026, so this
configuration is no longer running anywhere it can be re-measured. It is published
because:

- **The measurements are the reference point** for the two AMD repos. Their entire
  argument — that 4-bit costs compute on RDNA4 and none on Blackwell — is
  calibrated against the numbers here.
- **The configuration was complete and working**, not abandoned mid-tuning. Every
  number below was taken on a healthy server on 17 August 2026.
- **It should work unchanged on any 32 GB Blackwell card**, since nothing in it
  depends on the specific machine beyond VRAM size.

What that means practically: bug reports about this repo cannot be reproduced here.
The two AMD siblings are actively maintained; this one is preserved.

## Why this checkpoint

`sakamakismile/Qwen3.8-27B-MTP-NVFP4` (20.6 GB): NVFP4 W4A4 group-16, produced with
llm-compressor, **MTP head preserved in bf16**.

NVFP4 matters because it is not merely a 4-bit container. On Blackwell it is a
*native tensor-core format*: the weights are consumed at 4 bit without a
dequantization step. That is precisely what RDNA4 cannot do, and it is why the same
model in INT4 on an R9700 runs at 36.7 tok/s against 130 here — a 3.5× gap that no
amount of kernel tuning on the AMD side closed.

`compressed-tensors` is detected from the checkpoint, so **do not pass
`--quantization`** — doing so overrides the detection and can select a
non-native kernel, silently.

## The flag that matters: `--linear-backend`

`vllm serve --help=KernelConfig` lists `flashinfer_b12x` as *"FlashInfer b12x
CuteDSL NVFP4 GEMM (SM120+)"* — the native FP4 path for the consumer 5090.

Measured 17 Aug 2026, on a warm server:

| `LINEAR_BACKEND` | Kernel selected | 1 stream | 4 requests |
|---|---|---|---|
| `flashinfer_b12x` | `FlashInferB12xNvFp4LinearKernel` | 130.2 tok/s | 461.4 tok/s |
| `auto` | `FlashInferCutlassNvFp4LinearKernel` | 125.4 tok/s | 451.1 tok/s |

So: **`auto` does not fall back to Marlin** on this build — it picks a different
*native* NVFP4 kernel and performs the same within noise. The W4A16 fallback
reported in vLLM issue #47749 does not occur here. `LINEAR_BACKEND=flashinfer_b12x`
is set to pin the kernel across image updates, not to recover performance.

**Measurement trap:** the first pass after start-up pays FlashInfer kernel
autotuning. Cold, the same `auto` gave 75 tok/s and TTFT 1.18 s, against 125 tok/s
and 0.12 s warm. Always warm up before believing a comparison. `make bench` does.

## Measured performance

`scripts/bench.py`, unique-nonce prompts (no prefix cache),
`reasoning_effort=medium`, MTP with `num_speculative_tokens=3`.
Raw JSON in [`results/`](results/), method in [docs/benchmarks.md](docs/benchmarks.md).

~512-token prompts:

| Concurrency | Aggregate | Per user | TTFT p50 | TTFT p95 | MTP acc. |
|---|---|---|---|---|---|
| 1 | 130.2 tok/s | 130.3 | 0.12 s | 0.12 s | 72.5% |
| 2 | 248.7 | 127.2 | 0.20 s | 0.21 s | 77.2% |
| 4 | 461.4 | 118.2 | 0.25 s | 0.25 s | 76.9% |
| 8 | 757.2 | 102.8 | 0.36 s | 0.38 s | 74.4% |
| 16 | **791.0** | 72.7 | 0.47 s | 2.44 s | 74.4% |

~8k-token prompts:

| Concurrency | Aggregate | Per user | TTFT p50 | MTP acc. |
|---|---|---|---|---|
| 1 | 85.3 tok/s | 85.3 | 0.64 s | 55.1% |
| 2 | 134.2 | 74.3 | 1.01 s | 69.5% |
| 4 | 218.0 | 58.8 | 1.32 s | 79.9% |

The aggregate ceiling is **~790 tok/s**, three times the ~250 tok/s of the
llama.cpp setup on the same GPU. Prefill inferred from TTFT on 8k prompts is
~12,800 tok/s (llama.cpp: ~2,500). Against an SLA of "≥15 tok/s per user and TTFT
p95 ≤ 3 s" this machine holds **16 users** on short prompts and **4** on 8k
prompts, against 8 and 1–2 before.

## The VRAM budget

32,607 MiB usable.

| Component | Size |
|---|---|
| NVFP4 weights | 20.6 GB |
| MTP head (bf16, shares embeddings and `lm_head` with the target) | 0.79 GB |
| KV cache, fp8 | → **174,312 tokens** |
| CUDA graphs, activations, encoder cache | the rest |

fp8 KV costs 32 KiB per token: only 16 of the 64 layers are full-attention, the
other 48 are Gated DeltaNet with fixed-size recurrent state.

`MAX_MODEL_LEN` is a **per-request ceiling, not a reservation** — vLLM manages KV as
a shared paged pool, so llama.cpp's `ctx/slots` division does not apply. The model
is natively 262144, extensible to ~1M with YaRN (not configured). 131072 is chosen
because KV at 262k would cost ~8 GiB, leaving an uncomfortable margin next to
20.6 GB of weights.

## Installation

```bash
make download   # NVFP4 checkpoint, ~20.6 GB, resumable
make pull       # vLLM image with CUDA 13, ~23 GB
make up
make health && make smoke
```

Start-up measured at **1m41s** with a warm compile cache against **3m13s** cold
(`torch.compile` drops from 56 s to 4 s, engine init from ~124 s to 24 s). The
cache is keyed on the GEMM backend too, so changing `LINEAR_BACKEND` costs one
recompilation.

## Configuration

```dotenv
MAX_MODEL_LEN=131072            # per-request ceiling; native is 262144
MAX_NUM_SEQS=16                 # cheap here: no per-slot recurrent-state cost
GPU_MEM_UTIL=0.92
LINEAR_BACKEND=flashinfer_b12x  # pins the native NVFP4 GEMM
```

Note the contrast with the AMD siblings, where each slot costs ~144 MiB of DeltaNet
state and 16 slots is unaffordable. Here 16 slots is free, which is why the
aggregate throughput is so much higher.

`CHAT_TEMPLATE` points at `chat_template_compat.jinja`, the checkpoint's template
plus **one** addition: it accepts `reasoning_effort` `high` (→ `xhigh`) and `none`
(→ `low`). The original raises an exception — returned as **HTTP 500** — on any
value outside `xhigh|medium|low`, and clients on the Anthropic/OpenAI scale send
`high`. Claude Code, talking to `/v1/messages`, was blocked on exactly this.

`API_KEY` ships empty (no authentication) and `BIND_ADDR` is `0.0.0.0`. Review both
before exposing this: [SECURITY.md](SECURITY.md).

## MTP: why it beats DFlash, and what it costs you

Measured acceptance is **72–77%** on short prompts, against 18–31% for the DFlash
drafter in the [llama.cpp setup](https://github.com/n3xtgentech/muse-glimmer-5090)
on the same GPU. By position, on the first sample collected: 76.6% at position 0,
62% at 1, 47.6% at 2 — the decay is expected, since a position is only acceptable
if every earlier one is.

The reason is structural. The MTP head is *inside* the model and shares embeddings
and `lm_head` with the target (the startup logs say so). It is not a second model
like DFlash, so it costs no VRAM beyond the 0.79 GB of its own weights.

Four warnings vLLM prints at start-up, all true and all worth knowing:

- **`min_p` and `logit_bias` are rejected with HTTP 400** when speculative decoding
  is active — verified: *"not yet supported with speculative decoding"*. They are
  not silently ignored, so a client sending them sees errors unrelated to its
  prompt. `make smoke` checks this explicitly.
- `num_speculative_tokens > 1` runs more forward passes through the same MTP layer
  and *can* lower acceptance. 3 is the checkpoint's recommended value and holds up.
- `max_num_scheduled_tokens` is pinned to 2048 by the MTP configuration. Raising
  `--max-num-batched-tokens` is the lever if prefill on long prompts becomes the
  bottleneck (untested).
- CUDA graphs drop to `PIECEWISE` instead of `FULL_AND_PIECEWISE`: the FlashInfer
  backend does not support full graphs together with spec-decode.

## Tests

```bash
make lint              # shellcheck, yamllint, docker compose config
make test              # unit tests: no GPU, no weights, no CUDA
make test-integration  # against a running endpoint
python3 tests/_harness.py   # self-check with only the standard library
```

The unit suite runs `entrypoint.sh` for real against a stubbed `vllm` on `PATH` and
asserts on the argv it would have executed. It also asserts `LINEAR_BACKEND` can
never be set to a dequantizing kernel without the test failing — the one silent way
to lose the entire point of an NVFP4 checkpoint.

## Repository layout

| Path | Role |
|---|---|
| `docker-compose.yml` | service, NVIDIA passthrough, volumes, healthcheck |
| `.env.example` | every lever, commented |
| `entrypoint.sh` | `vllm serve` command assembly |
| `chat_template_compat.jinja` | template with the `reasoning_effort` alias for Claude Code |
| `scripts/download-model.sh` | fetch the checkpoint |
| `scripts/bench.py` | concurrency benchmark, same columns as the sibling repos |
| `scripts/smoke-test.sh` | functional check of a running endpoint |
| `results/` | raw measurements behind every number in the docs |

## Related

- [`qwen38-27b-r9700`](https://github.com/n3xtgentech/qwen38-27b-r9700) — the same model in INT4 on RDNA4: 36.7 tok/s after two optimizations, a 3.5× gap
- [`qwen36-moe-r9700`](https://github.com/n3xtgentech/qwen36-moe-r9700) — a MoE on the AMD card, which closes that gap to 1.8×
- [`muse-glimmer-5090`](https://github.com/n3xtgentech/muse-glimmer-5090) — llama.cpp on this same GPU: ~250 tok/s aggregate, with vision

## License

MIT — see [LICENSE](LICENSE).

Alessio Giustini <info@n3xtgentech.it> — Next Gen Technologies Italia,
[www.n3xtgentech.it](https://www.n3xtgentech.it)
