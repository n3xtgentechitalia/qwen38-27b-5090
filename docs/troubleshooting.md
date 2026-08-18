# Troubleshooting

Start with `make logs`. The entrypoint prints the full `vllm serve` command it
assembled before exec'ing it, so first check the flags match your `.env`.

Note the [status caveat](../README.md#status-the-reference-hardware-is-no-longer-in-the-machine):
this configuration is preserved rather than actively maintained, so what follows is
what was learned while it ran, not an open support channel.

## Throughput is ~75 tok/s instead of ~130

Almost certainly you measured cold. FlashInfer autotunes its kernels on the first
pass after start-up: cold gives 75 tok/s and TTFT 1.18 s, warm gives 125–130 and
0.12 s.

```bash
make bench     # warms up before measuring
```

If it stays low when warm, check which kernel was selected:

```bash
make logs | grep -oE '[A-Za-z]+NvFp4LinearKernel|MarlinLinearKernel'
```

Anything containing `NvFp4` is native and correct. `Marlin` is the W4A16 fallback
from vLLM issue #47749 — it dequantizes, which discards the entire reason for using
an NVFP4 checkpoint. Pin the kernel:

```dotenv
LINEAR_BACKEND=flashinfer_b12x
```

## `min_p is not yet supported with speculative decoding` (HTTP 400)

Working as documented, not a bug. With the MTP head active, `min_p` and `logit_bias`
are **rejected**, not ignored. The confusing part is that the error mentions a
sampling parameter while the client thinks the problem is its prompt.

Options: stop sending them, or clear `SPEC_CONFIG` and give up 1.5–2× in speed. The
model's recommended sampling includes `min_p 0`, which is the default anyway — so in
practice just do not send the field.

`make smoke` checks this explicitly, so you can confirm which side you are on.

## Claude Code (or another client) gets HTTP 500

This is the one that cost the most time. Qwen3.8's chat template raises on any
`reasoning_effort` outside `xhigh|medium|low` — and **there is no `high`** in that
list. Clients on the Anthropic/OpenAI scale send exactly `high`.

```dotenv
CHAT_TEMPLATE=/chat_template_compat.jinja
```

That file is the checkpoint's template plus the alias `high`→`xhigh`,
`none`→`low`. Confirm the mount arrived:

```bash
make logs | grep template
```

If the file is missing on the host, Docker silently creates a *directory* at the
mount path and the entrypoint warns that the template was not found, falling back to
the checkpoint's own — i.e. back to the 500s. `make test` asserts the file is
committed.

## No CUDA graphs, or `PIECEWISE` instead of `FULL_AND_PIECEWISE`

Expected with speculative decoding on: the FlashInfer backend does not support full
graphs alongside spec-decode. It costs some throughput and is not separable from the
MTP gain, which is much larger.

## `No available memory for the cache blocks`

Less common here than on the AMD siblings, since slots are cheap. In order:

```dotenv
GPU_MEM_UTIL=0.92       # already the shipped value
MAX_MODEL_LEN=98304     # each token costs 32 KiB of fp8 KV
```

Do not lower `MAX_NUM_SEQS` first: unlike llama.cpp, vLLM's KV pool is shared and
paged, so slots do not divide the context and reducing them frees very little.

## The reasoning text is missing from the response

This build's `qwen3` parser puts thinking in the **`reasoning`** field, not
`reasoning_content`. Clients that read only `reasoning_content` will not see it. The
answer in `content` is still correct.

If instead you see raw `<think>` tags inside `content`, the parser is not active:

```dotenv
REASONING_PARSER=qwen3
```

## A short answer comes back empty or truncated

With `reasoning_effort` high, the thinking block can consume all of `max_tokens`
before any visible answer is produced. Keep `max_tokens ≥ 4096`, or drop to
`medium`/`low`, or switch thinking off:

```jsonc
"chat_template_kwargs": {"enable_thinking": false}
```

## Tool calls come back as plain text

`TOOL_CALL_PARSER` must be set, and the entrypoint then adds
`--enable-auto-tool-choice` — one without the other is a silent no-op. `make test`
asserts the pairing.

```dotenv
TOOL_CALL_PARSER=qwen3_xml
```

## Every start recompiles (3m13s instead of 1m41s)

The `./cache` volume is missing, unwritable, or was invalidated. Note it is keyed on
the GEMM backend too, so a `LINEAR_BACKEND` change legitimately costs one
recompilation (`torch.compile` 56 s instead of 4 s, engine init ~124 s instead of
24 s).

## The container starts but runs on CPU

The NVIDIA device reservation did not take effect. Check the toolkit:

```bash
docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
```

If that fails, the NVIDIA Container Toolkit is not installed or configured.
`make test` asserts the reservation is present in `docker-compose.yml`, so the
problem is on the host side.

## The GPU disappeared from the PCI bus

On this machine the card was attached over OCuLink, and it did happen. A warm rescan
of the hotplug slots sometimes recovers it without a reboot. The sibling repo
[`muse-glimmer-5090`](https://github.com/n3xtgentech/muse-glimmer-5090) ships
`scripts/restart-with-gpu-recovery.sh`, which automates the diagnosis, the driver
reload and the rescan attempt.

## `make lint` fails on a clean clone

It needs `shellcheck` and `yamllint`, which are not runtime dependencies:

```bash
sudo apt install shellcheck && pip install yamllint
```

CI installs both. `make test` needs only `pip install -r tests/requirements.txt`, and
`python3 tests/_harness.py` needs nothing at all.
