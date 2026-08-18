# Benchmarks

Every performance claim comes from `scripts/bench.py` on the machine below, with raw
output committed under [`results/`](../results/).

**These measurements cannot be re-taken.** The RTX 5090 left this machine on 18
August 2026. What follows is the complete record as of 17 August 2026, on a healthy
server, and it is the reference the AMD sibling repos are calibrated against.

## Reference machine

| | |
|---|---|
| GPU | NVIDIA RTX 5090, 32 GB, sm_120 (Blackwell consumer) |
| Driver | 595.84 / CUDA 13.2 |
| Host | Ryzen AI 9 HX 370 (Strix Halo) |
| GPU link | **PCIe x4** — via OCuLink |
| Image | `vllm/vllm-openai:qwen38-x86_64-cu130` |
| Checkpoint | `sakamakismile/Qwen3.8-27B-MTP-NVFP4`, 20.6 GB |
| Date | 17 August 2026 |

## Method

```bash
python3 scripts/bench.py --levels 1,2,4,8,16 --prompt-tokens 512 \
  --max-tokens 200 --effort medium --label "what changed"
```

- **Warm up first, always.** This matters more here than anywhere else in the
  family: FlashInfer autotunes its kernels on the first pass. Cold, `auto` measured
  75 tok/s with TTFT 1.18 s; warm, 125 tok/s with TTFT 0.12 s. A cold run looks
  exactly like a regression.
- **Unique prompts.** A session nonce per request, so the prefix cache never hits.
- **Tokens, not SSE events.** Throughput comes from `usage.completion_tokens`. With
  MTP one chunk can carry several tokens; counting events understates throughput by
  roughly 3×.
- **Draft acceptance from `/metrics`.** Prometheus counters sampled before and after
  each level, so the rate is per-level, not cumulative.
- **`decode` column** excludes prefill.

## Results

### ~512-token prompts

[`results/p512.json`](../results/p512.json)

| conc | wall s | agg tok/s | per-user tok/s | decode tok/s | TTFT p50 | TTFT p95 | MTP acc. |
|---|---|---|---|---|---|---|---|
| 1 | 1.54 | 130.2 | 130.3 | 45.1 | 0.12 | 0.12 | 72.5% |
| 2 | 1.61 | 248.7 | 127.2 | 44.3 | 0.20 | 0.21 | 77.2% |
| 4 | 1.73 | 461.4 | 118.2 | 42.4 | 0.25 | 0.25 | 76.9% |
| 8 | 2.11 | 757.2 | 102.8 | 39.3 | 0.36 | 0.38 | 74.4% |
| 16 | 4.01 | **791.0** | 72.7 | 35.8 | 0.47 | 2.44 | 74.4% |

### ~8k-token prompts

[`results/p8k.json`](../results/p8k.json)

| conc | wall s | agg tok/s | per-user tok/s | decode tok/s | TTFT p50 | MTP acc. |
|---|---|---|---|---|---|---|
| 1 | 2.34 | 85.3 | 85.3 | 44.7 | 0.64 | 55.1% |
| 2 | 2.98 | 134.2 | 74.3 | 38.5 | 1.01 | 69.5% |
| 4 | 3.67 | 218.0 | 58.8 | 30.1 | 1.32 | 79.9% |

### GEMM backend comparison

[`results/auto.json`](../results/auto.json) (cold) and
[`results/auto-caldo.json`](../results/auto-caldo.json) (warm) against the
`flashinfer_b12x` runs above.

| `LINEAR_BACKEND` | State | 1 stream | 4 requests | TTFT p50 |
|---|---|---|---|---|
| `flashinfer_b12x` | warm | 130.2 | 461.4 | 0.12 s |
| `auto` | warm | 125.4 | 451.1 | 0.12 s |
| `auto` | **cold** | 75 | — | 1.18 s |

Two conclusions, and the second is the one worth keeping:

1. `auto` and `flashinfer_b12x` are equivalent within noise on this build. `auto`
   does **not** fall back to Marlin, contrary to vLLM issue #47749. The explicit
   setting pins the kernel against future image changes.
2. The cold/warm difference (75 vs 125 tok/s) is **larger than any difference
   between backends**. Any comparison taken without warming up is measuring
   autotuning, not kernels.

## Reading the concurrency curve

| | 1 request | 16 requests | ratio |
|---|---|---|---|
| Aggregate | 130.2 | 791.0 | 6.1× |
| Per user | 130.3 | 72.7 | 0.56× |
| TTFT p95 | 0.12 s | 2.44 s | 20× |

Per-user throughput only halves across a 16× increase in load, and TTFT p95 stays
under 3 s. Against an SLA of "≥15 tok/s per user, TTFT p95 ≤ 3 s" this holds **16
users** on short prompts and **4** on 8k prompts.

Prefill inferred from TTFT on 8k prompts is ~12,800 tok/s.

## Cross-hardware context

Same benchmark script and method across the family.

| Setup | conc 1 | conc 4 | conc 16 | notes |
|---|---|---|---|---|
| **This repo — NVFP4, native FP4** | **130.2** | **461.4** | **791.0** | reference |
| llama.cpp on the same 5090 | 98.8 | 164.7 | 235.9 | GGUF, DFlash drafting, vision |
| Qwen3.8-27B INT4 on R9700 | 36.7 | 74.5 | 71.6 | same model, emulated 4-bit |
| Qwen3.6-35B-A3B MoE on R9700 | 70.6 | 162.4 | — | 3B active weights |

The 3.5× over the same model on an R9700 is the cleanest measurement of what a
native 4-bit datatype is worth: identical model, identical architecture, identical
speculative decoding method. Everything else in the AMD repos is an attempt to
recover part of that gap.

The 3.4× over llama.cpp on the *same GPU* is a different claim — a paged KV pool and
an in-model MTP head against a GGUF runtime with a separate drafter. Not a like-for-
like runtime comparison, but it is the number that decided which one to run.

## Reproducing

You need a 32 GB Blackwell card.

```bash
make up && make health
make bench                                        # warms up, then measures
python3 scripts/bench.py --levels 1,2,4 --prompt-tokens 8192   # long prompts
```

To repeat the backend comparison, change `LINEAR_BACKEND` in `.env`, `make restart`,
**warm up**, then measure. Remember the compile cache is keyed on the backend, so the
first start after the change costs a full recompilation.
