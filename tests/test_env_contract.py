"""The .env contract.

Two failure modes these tests exist for:

1. A key the entrypoint reads is missing from .env.example, so a fresh clone
   silently runs on a hardcoded default instead of the documented value.
2. A key sits in .env.example that nothing reads any more — dead configuration
   that later readers will trust and tune.

The distinguishing feature of this setup is `LINEAR_BACKEND`: NVFP4 is a *native*
tensor-core format on Blackwell, and the wrong backend silently falls back to a
dequantizing kernel. That is what half these assertions protect.
"""

from __future__ import annotations

import json
import pathlib
import re

import pytest

from _harness import parse_dotenv

REQUIRED = [
    "VLLM_IMAGE",
    "BIND_ADDR",
    "HOST_PORT",
    "API_KEY",
    "MODEL",
    "ALIAS",
    "MAX_MODEL_LEN",
    "MAX_NUM_SEQS",
    "GPU_MEM_UTIL",
    "KV_CACHE_DTYPE",
    "SPEC_CONFIG",
    "CHAT_TEMPLATE",
    "REASONING_PARSER",
    "TOOL_CALL_PARSER",
    "LINEAR_BACKEND",
    "EXTRA_ARGS",
]


def test_all_required_keys_present(env_example):
    missing = [k for k in REQUIRED if k not in env_example]
    assert not missing, f"missing from .env.example: {missing}"


def test_no_undocumented_keys(env_example):
    extra = sorted(set(env_example) - set(REQUIRED))
    assert not extra, (
        f"keys in .env.example that nothing reads: {extra}. Either wire them up in "
        "entrypoint.sh / docker-compose.yml or delete them."
    )


def test_every_key_is_actually_consumed(repo, env_example):
    sources = (repo / "entrypoint.sh").read_text() + (repo / "docker-compose.yml").read_text()
    unused = [k for k in env_example if k not in sources]
    assert not unused, f"declared but never referenced: {unused}"


def test_no_rocm_levers_leaked_in(env_example):
    """A copy-paste from the AMD sibling would be inert here, and confusing."""
    rocm = [k for k in env_example if k.startswith(("VLLM_ROCM", "HIP_", "TORCH_BLAS"))
            or k in {"GPU_ARCH", "VIDEO_GID", "RENDER_GID", "ATTENTION_BACKEND"}]
    assert not rocm, f"ROCm-only variables have no effect on CUDA: {rocm}"


# --------------------------------------------------------------------- secrets


def test_api_key_is_empty_in_the_example(env_example):
    assert env_example["API_KEY"] == "", (
        "API_KEY must ship empty. Real keys belong in .env, which is gitignored."
    )


def test_no_secret_shaped_values(env_example):
    suspicious = {
        k: v
        for k, v in env_example.items()
        if re.fullmatch(r"[A-Za-z0-9+/=_-]{24,}", v) and k not in {"VLLM_IMAGE", "MODEL"}
    }
    assert not suspicious, f"these look like credentials: {list(suspicious)}"


# ------------------------------------------------------------- VRAM arithmetic


def test_gpu_mem_util_is_a_fraction(env_example):
    util = float(env_example["GPU_MEM_UTIL"])
    assert 0.0 < util <= 1.0, "GPU_MEM_UTIL is a fraction of total VRAM, not a percentage"


def test_gpu_mem_util_matches_the_documented_tuning(env_example):
    """0.92 is the measured value on 32,607 MiB of usable VRAM."""
    assert float(env_example["GPU_MEM_UTIL"]) == pytest.approx(0.92), (
        "docs/tuning.md derives 0.92 from a measured VRAM budget. Changing it "
        "requires redoing that arithmetic and updating the doc in the same commit."
    )


def test_context_within_the_model_native_limit(env_example):
    """262144 is native; 131072 is chosen because KV at 262k would cost ~8 GiB."""
    ctx = int(env_example["MAX_MODEL_LEN"])
    assert 0 < ctx <= 262144, "Qwen3.8-27B is a 262144-token model"


def test_kv_cache_dtype_is_fp8(env_example):
    """32 KiB/token instead of 64. Blackwell handles fp8 natively."""
    assert env_example["KV_CACHE_DTYPE"] in {"", "fp8", "fp8_e4m3"}


def test_slots_are_not_a_context_divisor(env_example):
    """Unlike llama.cpp, vLLM's KV pool is shared and paged.

    MAX_NUM_SEQS does not divide the context, so 16 slots is cheap here — the
    opposite of the AMD siblings, where each slot costs DeltaNet state.
    """
    assert int(env_example["MAX_NUM_SEQS"]) >= 8, (
        "on CUDA there is no per-slot recurrent-state cost that would justify "
        "fewer than 8 slots; if you lowered it, document why"
    )


# ------------------------------------------------------------- GEMM backend


def test_linear_backend_is_a_native_fp4_path(env_example):
    """The point of this whole setup.

    NVFP4 is a native Blackwell tensor-core format. `marlin` is a W4A16
    dequantizing kernel: selecting it would throw away the reason for choosing an
    NVFP4 checkpoint in the first place, silently.
    """
    backend = env_example["LINEAR_BACKEND"]
    assert backend in {"", "auto", "flashinfer_b12x", "flashinfer_cutlass", "cutlass"}, (
        f"LINEAR_BACKEND={backend!r} is not a native NVFP4 path. 'marlin' in "
        "particular is the W4A16 fallback reported in vLLM issue #47749."
    )


def test_image_is_a_cuda13_build(env_example):
    """cu12.x builds do not compile compute_120a, so NVFP4 kernels are absent."""
    image = env_example["VLLM_IMAGE"]
    assert "cu13" in image, (
        f"{image} is not a CUDA 13 build. The NVFP4 kernels for sm_120a need it."
    )


# -------------------------------------------------------------- MTP / spec cfg


def test_spec_config_is_valid_json(env_example):
    raw = env_example["SPEC_CONFIG"]
    if not raw:
        pytest.skip("speculative decoding disabled")
    cfg = json.loads(raw)
    assert cfg["method"] == "qwen3_5_mtp"
    assert 1 <= cfg["num_speculative_tokens"] <= 8


def test_spec_config_has_no_spaces(env_example):
    """docker compose does not quote env_file values: a space truncates it."""
    assert " " not in env_example["SPEC_CONFIG"]


# ------------------------------------------------------------- chat template


def test_compat_template_is_configured_and_committed(repo, env_example):
    """Without the alias, Claude Code gets a 500 from this model."""
    configured = env_example["CHAT_TEMPLATE"]
    assert configured, "empty CHAT_TEMPLATE means 500s for Anthropic-scale clients"
    local = repo / pathlib.Path(configured).name
    assert local.is_file(), f"{local.name} is referenced but not committed"
    assert "reasoning_effort" in local.read_text(), "the patched template lost its alias"


def test_compose_mounts_the_template_where_env_points(compose, env_example):
    target = env_example["CHAT_TEMPLATE"]
    mounts = " ".join(compose["services"]["vllm"]["volumes"])
    assert target in mounts, f"CHAT_TEMPLATE={target} is not mounted into the container"


# --------------------------------------------------------------- documentation


def test_readmes_stay_in_sync(repo):
    en = (repo / "README.md").read_text()
    it = (repo / "README.it.md").read_text()
    n_en = len(re.findall(r"^## ", en, re.M))
    n_it = len(re.findall(r"^## ", it, re.M))
    assert n_en == n_it, (
        f"README.md has {n_en} sections, README.it.md has {n_it}: they have drifted"
    )


def test_documented_defaults_match_the_example(repo, env_example):
    readme = (repo / "README.md").read_text()
    for key in ("MAX_MODEL_LEN", "MAX_NUM_SEQS", "GPU_MEM_UTIL", "LINEAR_BACKEND"):
        assert f"{key}={env_example[key]}" in readme, (
            f"README.md does not show {key}={env_example[key]}; either the doc or "
            "the example is stale"
        )


def test_example_env_is_parseable_by_compose_rules(repo):
    parsed = parse_dotenv(repo / ".env.example")
    assert parsed, ".env.example produced no keys"
    assert not any(k.startswith("export") for k in parsed)
