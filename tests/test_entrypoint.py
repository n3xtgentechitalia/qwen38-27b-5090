"""What entrypoint.sh actually hands to `vllm serve`.

The entrypoint is the only place where configuration becomes a command line, so a
silent mistake here is a silent misconfiguration in production — the server still
starts, it just serves something other than what .env says. These tests run it for
real against a stubbed `vllm` and inspect the argv.

Unlike the ROCm siblings there is no GPU-selection logic to test: the CUDA runtime
gets its device from the NVIDIA container toolkit, and there is only one.
"""

from __future__ import annotations

import pathlib

import pytest


# ------------------------------------------------------------ the basic shape


def test_serve_is_the_first_argument(run_entrypoint):
    r = run_entrypoint()
    assert r.rc == 0, r.stdout
    assert r.argv[0] == "serve"


def test_model_path_is_positional(run_entrypoint):
    r = run_entrypoint()
    assert r.argv[1].endswith("fake-checkpoint")
    assert "--model" not in r.argv, "vLLM takes the model as a positional argument"


def test_no_quantization_flag_is_passed(run_entrypoint):
    """compressed-tensors is detected from the checkpoint.

    Passing --quantization explicitly overrides that detection and can select a
    non-native kernel — the opposite of what this setup is for.
    """
    r = run_entrypoint()
    assert "--quantization" not in r.argv


def test_alias_is_what_clients_request(run_entrypoint):
    r = run_entrypoint(ALIAS="qwen3.8-27b")
    assert r.value_of("--served-model-name") == "qwen3.8-27b"


def test_binds_inside_the_container_not_the_host_port(run_entrypoint):
    """8000 in-container; the host mapping is docker-compose's job."""
    r = run_entrypoint(HOST_PORT="9999")
    assert r.value_of("--port") == "8000"
    assert r.value_of("--host") == "0.0.0.0"


def test_missing_model_directory_fails_loudly(run_entrypoint):
    r = run_entrypoint(model_exists=False)
    assert r.rc != 0
    assert "modello non trovato" in r.stdout
    assert r.argv == [], "vllm must not be executed when the weights are absent"


# ------------------------------------------------------ context and concurrency


def test_tuned_values_reach_the_command_line(run_entrypoint):
    r = run_entrypoint(MAX_MODEL_LEN="131072", MAX_NUM_SEQS="16", GPU_MEM_UTIL="0.92")
    assert r.value_of("--max-model-len") == "131072"
    assert r.value_of("--max-num-seqs") == "16"
    assert r.value_of("--gpu-memory-utilization") == "0.92"


def test_fallbacks_exist(run_entrypoint):
    """A missing .env must still produce a runnable command."""
    r = run_entrypoint(MAX_MODEL_LEN="", MAX_NUM_SEQS="", GPU_MEM_UTIL="")
    assert r.value_of("--max-model-len") == "131072"
    assert r.value_of("--max-num-seqs") == "16"
    assert r.value_of("--gpu-memory-utilization") == "0.92"


# ----------------------------------------------------------------- KV cache


def test_kv_cache_dtype_passed_when_set(run_entrypoint):
    r = run_entrypoint(KV_CACHE_DTYPE="fp8")
    assert r.value_of("--kv-cache-dtype") == "fp8"


def test_kv_cache_flag_omitted_when_empty(run_entrypoint):
    r = run_entrypoint(KV_CACHE_DTYPE="")
    assert "--kv-cache-dtype" not in r.argv


# ------------------------------------------------------------- GEMM backend
#
# The flag this setup exists to pin: it decides whether the 5090's FP4 tensor
# cores are used at all.


def test_linear_backend_passed_when_set(run_entrypoint):
    r = run_entrypoint(LINEAR_BACKEND="flashinfer_b12x")
    assert r.value_of("--linear-backend") == "flashinfer_b12x"


def test_linear_backend_omitted_when_empty(run_entrypoint):
    """Empty means let vLLM choose, which also lands on a native NVFP4 kernel."""
    r = run_entrypoint(LINEAR_BACKEND="")
    assert "--linear-backend" not in r.argv


@pytest.mark.parametrize("backend", ["auto", "flashinfer_b12x", "flashinfer_cutlass",
                                     "cutlass", "marlin"])
def test_documented_backends_are_all_accepted(run_entrypoint, backend):
    r = run_entrypoint(LINEAR_BACKEND=backend)
    assert r.value_of("--linear-backend") == backend


# --------------------------------------------------- speculative decoding (MTP)


def test_spec_config_passed_verbatim(run_entrypoint, env_example):
    spec = env_example["SPEC_CONFIG"]
    r = run_entrypoint(SPEC_CONFIG=spec)
    assert r.value_of("--speculative-config") == spec


def test_spec_config_survives_json_quoting(run_entrypoint):
    """The value contains braces and quotes; word splitting would mangle it."""
    r = run_entrypoint(SPEC_CONFIG='{"method":"qwen3_5_mtp","num_speculative_tokens":3}')
    assert r.count("--speculative-config") == 1
    assert r.value_of("--speculative-config").endswith("}")


def test_empty_spec_config_disables_drafting(run_entrypoint):
    r = run_entrypoint(SPEC_CONFIG="")
    assert "--speculative-config" not in r.argv
    assert "disattivato" in r.stdout


# ------------------------------------------------------------- chat template


def test_shipped_compat_template_exists(repo, env_example):
    """Qwen3.8's own template raises on reasoning_effort values it does not know.

    Claude Code sends 'high' on /v1/messages, which the checkpoint template rejects
    with a 500. CHAT_TEMPLATE points at a patched copy aliasing high->xhigh and
    none->low, and that file must actually be committed — a missing bind-mount
    source makes Docker create a directory at that path.
    """
    configured = env_example["CHAT_TEMPLATE"]
    assert configured, "empty CHAT_TEMPLATE means 500s for Anthropic-scale clients"
    local = repo / pathlib.Path(configured).name
    assert local.is_file(), f"{local.name} is referenced but not committed"
    assert "reasoning_effort" in local.read_text(), "the patched template lost its alias"


def test_missing_template_file_warns_and_falls_back(run_entrypoint):
    r = run_entrypoint(CHAT_TEMPLATE="/does/not/exist.jinja")
    assert r.rc == 0, "a missing template must not stop the server"
    assert "--chat-template" not in r.argv
    assert "non trovato" in r.stdout


def test_existing_template_file_is_used(run_entrypoint, tmp_path):
    tpl = tmp_path / "tpl.jinja"
    tpl.write_text("{{ messages }}")
    r = run_entrypoint(CHAT_TEMPLATE=str(tpl))
    assert r.value_of("--chat-template") == str(tpl)


def test_chat_template_omitted_when_unset(run_entrypoint):
    r = run_entrypoint(CHAT_TEMPLATE="")
    assert "--chat-template" not in r.argv


# ------------------------------------------------------- parsers and tool calls


def test_tool_calling_requires_auto_choice(run_entrypoint):
    """--tool-call-parser without --enable-auto-tool-choice is a silent no-op."""
    r = run_entrypoint(TOOL_CALL_PARSER="qwen3_xml")
    assert "--enable-auto-tool-choice" in r.argv
    assert r.value_of("--tool-call-parser") == "qwen3_xml"


def test_no_tool_flags_when_parser_unset(run_entrypoint):
    r = run_entrypoint(TOOL_CALL_PARSER="")
    assert "--enable-auto-tool-choice" not in r.argv
    assert "--tool-call-parser" not in r.argv


def test_reasoning_parser_passed(run_entrypoint):
    r = run_entrypoint(REASONING_PARSER="qwen3")
    assert r.value_of("--reasoning-parser") == "qwen3"


# ------------------------------------------------------------------- security


def test_api_key_passed_when_set(run_entrypoint):
    r = run_entrypoint(API_KEY="s3cret-token")
    assert r.value_of("--api-key") == "s3cret-token"


def test_empty_api_key_produces_an_explicit_warning(run_entrypoint):
    """The open-endpoint warning is the only signal the operator gets."""
    r = run_entrypoint(API_KEY="")
    assert "--api-key" not in r.argv
    assert "nessuna API key" in r.stdout


# ------------------------------------------------------------------ extra args


def test_extra_args_are_word_split(run_entrypoint):
    r = run_entrypoint(EXTRA_ARGS="--max-num-batched-tokens 4096")
    assert r.value_of("--max-num-batched-tokens") == "4096"


# ------------------------------------------------------------------ operability


def test_final_command_is_echoed_before_exec(run_entrypoint):
    """Startup logs must show the exact command, for post-mortems."""
    r = run_entrypoint()
    assert "comando finale:" in r.stdout
    assert "vllm serve" in r.stdout


@pytest.mark.parametrize("flag", ["--max-model-len", "--max-num-seqs",
                                  "--gpu-memory-utilization"])
def test_no_duplicate_flags(run_entrypoint, flag):
    """A duplicated flag means vLLM silently uses the last one."""
    assert run_entrypoint().count(flag) == 1
