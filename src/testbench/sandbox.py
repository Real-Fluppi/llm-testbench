"""Run untrusted, model-generated Python with a timeout and resource limits.

Defence in depth: this process-level isolation is NOT a security boundary on its own. Run code
benchmarks inside the provided container (no network, read-only, no capabilities; see README).

Implementation notes: limits are applied by a tiny launcher that then exec()s the program, instead of
subprocess' preexec_fn (which is unsafe with threads). Each program gets its own process group, and the
whole group is killed on timeout, so forked children can't outlive the check.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import signal
import subprocess
import sys
import tempfile

TIMEOUT_S = 10
MEM_BYTES = 1 << 30
# base interpreter, not a venv shim: untrusted code gets the stdlib only, and 'nobody' can execute it
PYTHON = os.path.realpath(getattr(sys, "_base_executable", sys.executable))

_LAUNCH = """
import os, resource, sys
for lim, v in ((resource.RLIMIT_CPU, {cpu}), (resource.RLIMIT_AS, {mem}), (resource.RLIMIT_FSIZE, 10 << 20),
               (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)):
    try:
        resource.setrlimit(lim, (v, v))
    except (ValueError, OSError):  # e.g. RLIMIT_AS is unsupported on macOS
        pass
if os.geteuid() == 0:  # never run untrusted code as root
    try:
        os.setgroups([]); os.setgid(65534); os.setuid(65534)
    except PermissionError:  # root without CAP_SETUID: only inside the locked-down container
        pass
os.execv(sys.executable, [sys.executable, "-I", "-B", sys.argv[1]])
"""


def run(program: str, timeout: float = TIMEOUT_S) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="tb-sbx-") as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        os.chmod(d, 0o755)
        os.chmod(path, 0o644)
        cmd = [PYTHON, "-I", "-c", _LAUNCH.format(cpu=int(timeout) + 1, mem=MEM_BYTES), path]
        p = subprocess.Popen(cmd, cwd=d, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
        try:
            _, err = p.communicate(timeout=timeout)
            return p.returncode == 0, (err or "")[-500:]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)   # also kills anything the program forked
            except (ProcessLookupError, PermissionError):
                pass
            p.communicate()                        # reap and close the pipes


def run_many(programs: list[str], workers: int | None = None) -> list[tuple[bool, str]]:
    from .hardware import cpu_quota

    with cf.ThreadPoolExecutor(max_workers=workers or min(8, cpu_quota())) as ex:
        return list(ex.map(run, programs))
