"""Run untrusted, model-generated Python with a timeout and resource limits.

Defence in depth: this process-level isolation is NOT a security boundary on its own. Run code
benchmarks inside the provided container with networking disabled (see README: code sandbox).
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import subprocess
import sys
import tempfile

TIMEOUT_S = 10
# base interpreter, not a venv shim: untrusted code gets the stdlib only, and 'nobody' can execute it
PYTHON = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
MEM_BYTES = 1 << 30


def _limits():  # runs in the child before exec (POSIX only)
    import resource

    for lim, val in ((resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S)),
                     (resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES)),
                     (resource.RLIMIT_FSIZE, (10 << 20, 10 << 20)),
                     (resource.RLIMIT_CORE, (0, 0))):
        try:
            resource.setrlimit(lim, val)
        except (ValueError, OSError):  # e.g. RLIMIT_AS is unsupported on macOS
            pass
    os.setsid()
    if os.geteuid() == 0:  # never run untrusted code as root: drop to 'nobody'
        try:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
        except PermissionError:
            # root without CAP_SETUID only happens inside our locked-down container
            # (--cap-drop ALL, read-only rootfs, no network), which is then the boundary
            pass


def run(program: str, timeout: float = TIMEOUT_S) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="tb-sbx-") as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        os.chmod(d, 0o755)
        os.chmod(path, 0o644)
        try:
            p = subprocess.run([PYTHON, "-I", path], cwd=d, capture_output=True, text=True,
                               timeout=timeout, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
                               preexec_fn=_limits if os.name == "posix" else None, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return p.returncode == 0, (p.stderr or "")[-500:]


def run_many(programs: list[str], workers: int | None = None) -> list[tuple[bool, str]]:
    with cf.ThreadPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 1)) as ex:
        return list(ex.map(run, programs))
