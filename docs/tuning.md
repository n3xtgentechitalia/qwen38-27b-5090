# Tuning rationale

Why each shipped value is what it is. This setup has far fewer coupled constraints
than its AMD siblings, for one reason: on Blackwell NVFP4 is a native tensor-core
format, so nothing here is fighting a dequantization tax.

## The one fact that explains the whole configuration

**NVFP4 is not a 4-bit container on this hardware, it is a 4-bit datatype.**
Blackwell's FP4 tensor cores consume the weights directly. There is no
dequantization step, so 4-bit saves both VRAM *and* compute.

Everything downstream follows:

- **Single-stream latency is high** (130 tok/s) because a forward pass is genuinely
  cheap, not because of any tuning here.
- **Concurrency is nearly free.** 130 → 791 tok/s from 1 to 16 requests: 6× the
  output for 16× the work, and per-user throughput only falls from 130 to 73.
- **Speculative decoding matters less than on AMD.** It is worth 1.5–2× here against
  2.8× on RDNA4 — precisely because the forward pass it is trying to amortize is
  already cheap.

The comparison that makes this concrete: the same model, same speculative decoding,
in INT4 on an R9700 runs at **36.7 tok/s** against **130** here. Same 4-bit weights,
same architecture. The entire 3.5× is the difference between a native format and an
emulated one. That is the finding the
[AMD sibling repo](https://github.com/n3xtgentech/qwen38-27b-r9700) documents from
the other side.

## The GEMM backend

```dotenv
LINEAR_BACKEND=flashinfer_b12x
```

`vllm serve --help=KernelConfig` describes it as *"FlashInfer b12x CuteDSL NVFP4
GEMM (SM120+)"* — the native FP4 path for the consumer 5090 (sm_120a).

Measured 17 Aug 2026, warm server, everything else held constant:

| `LINEAR_BACKEND` | Kernel selected | 1 stream | 4 requests |
|---|---|---|---|
| `flashinfer_b12x` | `FlashInferB12xNvFp4LinearKernel` | 130.2 tok/s | 461.4 tok/s |
| `auto` | `FlashInferCutlassNvFp4LinearKernel` | 125.4 tok/s | 451.1 tok/s |

**The interesting result is a negative one.** vLLM issue #47749 reports `auto`
falling back to a Marlin W4A16 kernel on some builds — which would dequantize, and
throw away the reason for choosing NVFP4. That does not happen on this build: `auto`
picks a *different native* NVFP4 kernel and performs identically within noise.

So `flashinfer_b12x` is set to **pin** the kernel across image updates, not to
recover performance. If a future image regresses to Marlin, this line prevents it
silently. `tests/test_env_contract.py` fails if anyone sets `LINEAR_BACKEND=marlin`.

Two operational notes:

- **The compile cache is keyed on the backend.** Changing `LINEAR_BACKEND` costs one
  full recompilation (start-up 3m13s instead of 1m41s).
- **Never measure cold.** The first pass after start-up pays FlashInfer kernel
  autotuning: the same `auto` gave 75 tok/s and TTFT 1.18 s cold, against 125 tok/s
  and 0.12 s warm. A cold measurement looks exactly like a regression.

## The image

```dotenv
VLLM_IMAGE=vllm/vllm-openai:qwen38-x86_64-cu130
```

A CUDA 13 build is not optional: **cu12.x builds do not compile `compute_120a`**, so
the NVFP4 kernels simply are not present. A test asserts the image tag contains
`cu13`, because the failure mode otherwise is a working server on a fallback kernel.

## The VRAM budget

32,607 MiB usable.

| Item | Cost |
|---|---|
| NVFP4 weights | 20.6 GB |
| MTP head, bf16 | 0.79 GB |
| KV cache, fp8 | 32 KiB per token → 174,312 tokens |
| KV cache, bf16 | 64 KiB per token |
| CUDA graphs, activations, image encoder cache | the rest |

Only 16 of the 64 layers are full-attention; the other 48 are Gated DeltaNet with
fixed-size recurrent state, which is why KV is so cheap per token.

**`MAX_MODEL_LEN` is a ceiling, not a reservation.** vLLM manages KV as a shared
paged pool, so unlike llama.cpp there is no `ctx/slots` division and no reason to
keep slots low. 131072 is chosen because KV at the model's native 262144 would cost
~8 GiB, which next to 20.6 GB of weights leaves an uncomfortable margin. The model
also supports ~1M with YaRN, not configured here.

**`MAX_NUM_SEQS=16` is nearly free**, and this is the sharpest contrast with the AMD
siblings. There, each slot costs ~144 MiB of DeltaNet recurrent state and 16 slots
is simply unaffordable alongside the MTP head. Here the same 16 slots is what
produces 791 tok/s aggregate.

## Speculative decoding (MTP)

```dotenv
SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}
```

Acceptance 72–77% on short prompts, falling to 55% on 8k prompts at concurrency 1
and recovering to ~80% at concurrency 4. By position on the first sample: 76.6% at
position 0, 62% at 1, 47.6% at 2 — expected decay, since a position only counts if
every earlier one was accepted.

The head is *inside* the model and shares embeddings and `lm_head` with the target,
which the startup logs confirm. It is not a second model, so it costs no VRAM beyond
its 0.79 GB of weights. Compare with the DFlash drafter in the
[llama.cpp setup](https://github.com/n3xtgentech/muse-glimmer-5090) on this same
GPU: a separate GGUF, and 18–31% acceptance.

Four consequences vLLM warns about at start-up, all verified:

| Warning | Reality |
|---|---|
| `min_p`, `logit_bias` unsupported | **HTTP 400**, not silently ignored. A client sending them gets an error unrelated to its prompt. |
| `num_speculative_tokens > 1` may lower acceptance | More forward passes through the same MTP layer. 3 is the checkpoint's recommendation and holds. |
| `max_num_scheduled_tokens` forced to 2048 | Raising `--max-num-batched-tokens` is the lever if long-prompt prefill becomes the bottleneck. Untested. |
| CUDA graphs become `PIECEWISE` | The FlashInfer backend does not support full graphs with spec-decode. Costs some throughput; not separable from the MTP gain. |

## The chat template patch

`chat_template_compat.jinja` is the checkpoint's own template plus one alias:
`reasoning_effort` `high` → `xhigh` and `none` → `low`.

Qwen3.8's template raises an exception — which vLLM returns as **HTTP 500** — on any
value outside `xhigh|medium|low`. Note what is missing from that list: **there is no
`high`**. Clients on the Anthropic/OpenAI scale send exactly that, so Claude Code
talking to `/v1/messages` was blocked on a server that was otherwise perfectly
healthy.

Clearing `CHAT_TEMPLATE` returns to the checkpoint's template, and to the 500s. The
`./models` volume is mounted read-only, so the original was never modified.

## Model-specific parameters

- **Recommended sampling** — thinking: `temp 1.0`, `top_p 0.95`, `top_k 20`,
  `min_p 0`. Non-thinking: `temp 0.7`, `top_p 0.80`, `top_k 20`,
  `presence_penalty 1.5`. Note `min_p` cannot be sent at all while MTP is on.
- **Reasoning can be switched off**, unlike the llama.cpp setup:
  `chat_template_kwargs: {"enable_thinking": false}`. Depth is `reasoning_effort`:
  `xhigh` (the template default), `medium`, `low`.
- **Thinking arrives in the `reasoning` field**, not `reasoning_content` — that is
  this build's `qwen3` parser. Clients reading only `reasoning_content` will not see
  it, though `content` is still correct.
- With high effort a short answer can spend all of `max_tokens` inside the thinking
  block. Keep `max_tokens ≥ 4096`, or drop to `medium`/`low`.
- Context: 131,072 per request.

## What is left on the table

- **`--max-num-batched-tokens`**, the documented lever for long-prompt prefill under
  the MTP's 2048-token scheduling cap. Never swept.
- **YaRN for ~1M context.** Not configured, not measured.
- **262144 native context**, at ~8 GiB of KV.
- **`--limit-mm-per-prompt`** to drop the image encoder cache if you never send
  images.
