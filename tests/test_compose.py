"""docker-compose.yml invariants.

CUDA passthrough is less fiddly than ROCm's, but the failure modes that remain are
quiet ones: a missing device reservation means the container starts and runs on CPU,
and a missing bind-mount source makes Docker silently create a directory.
"""

from __future__ import annotations

from pathlib import Path


def service(compose: dict) -> dict:
    services = compose["services"]
    assert len(services) == 1, "one model per container; the port is shared"
    return next(iter(services.values()))


# ------------------------------------------------------------- GPU passthrough


def test_nvidia_device_is_reserved(compose):
    devices = service(compose)["deploy"]["resources"]["reservations"]["devices"]
    assert devices, "no GPU reservation: the container would run on CPU"
    assert devices[0]["driver"] == "nvidia"
    assert "gpu" in devices[0]["capabilities"]


def test_no_rocm_passthrough_leaked_in(compose):
    """A copy-paste from the AMD sibling would be inert and misleading here."""
    svc = service(compose)
    assert "/dev/kfd" not in str(svc.get("devices", [])), "that is the ROCm compute node"
    assert "group_add" not in svc, "render/video GIDs are a ROCm concern"
    assert "seccomp:unconfined" not in str(svc.get("security_opt", [])), (
        "the seccomp exception exists for /dev/kfd ioctls; CUDA does not need it, "
        "and widening the syscall surface for no reason is a regression"
    )


# ------------------------------------------------------------------- volumes


def test_weights_are_mounted_read_only(compose):
    mounts = service(compose)["volumes"]
    models = [m for m in mounts if m.startswith("./models:")]
    assert models, "no ./models mount"
    assert models[0].endswith(":ro"), "model weights must be read-only"


def test_entrypoint_is_mounted_not_baked(compose):
    """Editing the entrypoint must not require rebuilding a 23 GB image."""
    mounts = service(compose)["volumes"]
    assert any(m.startswith("./entrypoint.sh:") for m in mounts)
    assert service(compose)["entrypoint"] == ["/entrypoint.sh"]


def test_compile_cache_is_persisted(compose):
    """Without this volume every restart recompiles: ~60 s added to start-up."""
    mounts = " ".join(service(compose)["volumes"])
    assert "cache" in mounts


def test_every_bind_mount_source_exists(repo, compose):
    """A missing source makes Docker create a DIRECTORY with that name."""
    for mount in service(compose)["volumes"]:
        src = mount.split(":")[0]
        if not src.startswith("./"):
            continue
        path = repo / src[2:]
        if path.suffix in {".sh", ".jinja", ".yml", ".json"}:
            assert path.is_file(), (
                f"{src} is mounted but is not a file in the repo — Docker would "
                "create a directory at that path"
            )


# ---------------------------------------------------------------- operability


def test_healthcheck_allows_a_slow_first_load(compose):
    """20.6 GB over PCIe x4 plus CUDA graph capture."""
    hc = service(compose)["healthcheck"]
    assert hc["start_period"].endswith("s")
    assert int(hc["start_period"].rstrip("s")) >= 600


def test_healthcheck_does_not_depend_on_curl(compose):
    """The vLLM images do not all ship curl."""
    test = " ".join(service(compose)["healthcheck"]["test"])
    assert "curl" not in test
    assert "urllib" in test


def test_logs_are_capped(compose):
    opts = service(compose)["logging"]["options"]
    assert opts["max-size"], "an uncapped json-file driver will fill the disk"
    assert int(opts["max-file"]) >= 2


def test_ipc_host_and_unlimited_memlock(compose):
    svc = service(compose)
    assert svc["ipc"] == "host", "vLLM workers share memory; the default /dev/shm is tiny"
    assert svc["ulimits"]["memlock"] == -1


def test_port_mapping_is_configurable(compose):
    ports = service(compose)["ports"]
    assert any("BIND_ADDR" in p and "HOST_PORT" in p for p in ports), (
        "BIND_ADDR must stay overridable so the endpoint can be bound to localhost"
    )


def test_container_and_project_names_match_the_repo(compose):
    assert compose["name"] == "qwen38"
    assert service(compose)["container_name"] == "qwen38"


def test_hub_is_offline(compose):
    """Weights are on disk; a start-time hub call is a needless failure mode."""
    assert service(compose)["environment"]["HF_HUB_OFFLINE"] == "1"


# --------------------------------------------------------------- repo hygiene


def test_gitignore_excludes_secrets_and_weights(repo):
    text = (repo / ".gitignore").read_text()
    for pattern in (".env", "models/*", "cache/"):
        assert pattern in text, f"{pattern} is not gitignored"
    assert "!.env.example" in text


def test_scripts_are_executable(repo):
    for script in Path(repo / "scripts").glob("*.sh"):
        assert script.stat().st_mode & 0o111, f"{script.name} is not executable"
    assert (repo / "entrypoint.sh").stat().st_mode & 0o111
