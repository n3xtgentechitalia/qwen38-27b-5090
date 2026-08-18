"""Test mechanics, with no dependency on pytest.

Kept separate from conftest.py for two reasons: the fixtures become three-line
wrappers, and the machinery itself can be exercised on a machine with nothing but
the standard library:

    python3 tests/_harness.py     # self-check of the harness

The suite proper still needs pytest (`pip install -r tests/requirements.txt`).

Why a stub instead of mocking: entrypoint.sh is a shell script, and the thing worth
testing is the argv it hands to `vllm serve`. Putting a fake `vllm` earlier on PATH
captures exactly that, with the real script doing the real work — and it means the
suite runs with no CUDA, no GPU and no 20 GB of weights.
"""

from __future__ import annotations

import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser matching what docker compose accepts.

    Deliberately strict: no `export`, no interpolation, no multi-line values. If a
    real .env ever needs one of those, the contract has changed and a test should
    fail rather than quietly paper over it.
    """
    out: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise AssertionError(f"{path.name}:{lineno}: not a KEY=VALUE line: {raw!r}")
        key, value = line.split("=", 1)
        # Strip an inline comment, but only when it is unambiguously one:
        # `0.0.0.0    # note` yes, `{"method":"x"}` no.
        if "#" in value and not value.lstrip().startswith(("{", "[", '"', "'")):
            head, _, _tail = value.partition("#")
            if head != head.rstrip():
                value = head
        out[key.strip()] = value.strip()
    return out


@dataclass
class Run:
    """The outcome of a dry run of entrypoint.sh."""

    rc: int
    stdout: str
    argv: list[str] = field(default_factory=list)

    @property
    def flags(self) -> str:
        return " ".join(self.argv)

    def value_of(self, flag: str) -> str | None:
        """The argument following `flag`, or None when the flag is absent."""
        if flag not in self.argv:
            return None
        i = self.argv.index(flag)
        return self.argv[i + 1] if i + 1 < len(self.argv) else ""

    def count(self, flag: str) -> int:
        return self.argv.count(flag)


def write_stub(path: Path, argv_out: Path) -> None:
    """A fake `vllm` that records its argv and exits 0."""
    path.write_text(
        "#!/usr/bin/env bash\n"
        "# Stub used by the test suite: records argv instead of serving.\n"
        'if [ "${1:-}" = "--version" ]; then echo "0.11.0 (stub)"; exit 0; fi\n'
        f'printf "%s\\n" "$@" > {shlex.quote(str(argv_out))}\n'
        "exit 0\n"
    )
    path.chmod(0o755)


def run_entrypoint(
    tmp_path: Path,
    model_exists: bool = True,
    repo: Path = REPO,
    **env: str,
) -> Run:
    """Run entrypoint.sh against a stubbed `vllm` and report what it would exec.

    Keyword arguments become environment variables. The default keeps the run
    hermetic: an existing (empty) model directory, because the entrypoint checks
    for one before doing anything else.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True, parents=True)
    argv_out = tmp_path / "argv.txt"
    argv_out.unlink(missing_ok=True)
    write_stub(bin_dir / "vllm", argv_out)

    model_dir = tmp_path / "models" / "fake-checkpoint"
    if model_exists:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text("{}")

    full_env: dict[str, str] = {
        "PATH": f"{bin_dir}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "MODEL": str(model_dir),
    }
    full_env.update({k: str(v) for k, v in env.items()})

    proc = subprocess.run(
        ["bash", str(repo / "entrypoint.sh")],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    argv = argv_out.read_text().splitlines() if argv_out.exists() else []
    return Run(rc=proc.returncode, stdout=proc.stdout + proc.stderr, argv=argv)


# --------------------------------------------------------------------- self-check


def selfcheck() -> int:
    """Verify the harness itself works. Standard library only."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    env = parse_dotenv(REPO / ".env.example")
    check("parses .env.example", len(env) > 10, f"{len(env)} keys")
    check(
        "keeps JSON values intact",
        env.get("SPEC_CONFIG", "").endswith("}") or env.get("SPEC_CONFIG") == "",
        env.get("SPEC_CONFIG", "<absent>"),
    )
    check("strips inline comments", env.get("BIND_ADDR") == "0.0.0.0", repr(env.get("BIND_ADDR")))

    with tempfile.TemporaryDirectory() as td:
        r = run_entrypoint(Path(td))
        check("entrypoint runs", r.rc == 0, r.stdout[-400:] if r.rc else "")
        check("captures argv", r.argv[:1] == ["serve"], r.flags[:120])
        check("reads env", r.value_of("--served-model-name") is not None, r.flags[:120])

    with tempfile.TemporaryDirectory() as td:
        r = run_entrypoint(Path(td), LINEAR_BACKEND="flashinfer_b12x")
        check("passes the GEMM backend", r.value_of("--linear-backend") == "flashinfer_b12x",
              r.flags[:160])

    with tempfile.TemporaryDirectory() as td:
        r = run_entrypoint(Path(td), model_exists=False)
        check("fails without weights", r.rc != 0 and not r.argv, f"rc={r.rc}")

    width = max(len(n) for n, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        mark = "\033[1;32mok\033[0m  " if ok else "\033[1;31mFAIL\033[0m"
        print(f"  {mark} {name.ljust(width)}  {detail if not ok else ''}".rstrip())
        failed += not ok
    print(f"\n  {len(checks) - failed}/{len(checks)} harness checks passed")
    if failed:
        return 1
    print("  run the full suite with: python3 -m pytest tests -v")
    return 0


if __name__ == "__main__":
    raise SystemExit(selfcheck())
