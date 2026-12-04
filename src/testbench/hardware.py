"""Detect what this machine can run, so the same command works on any computer."""
from __future__ import annotations

import importlib.util
import os
import platform
from dataclasses import dataclass


@dataclass
class Hardware:
    device: str          # cuda | mps | cpu
    gpu_count: int
    gpu_names: list[str]
    torch_version: str | None


def has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def cpu_quota() -> int:
    """CPUs actually available to this process: cgroup quota (Docker/K8s limits) and affinity, not host cores."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:  # cgroup v2
        quota, period = _read("/sys/fs/cgroup/cpu.max").split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:  # cgroup v1
            q = int(_read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
            p = int(_read("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
            if q > 0:
                n = min(n, max(1, q // p))
        except (OSError, ValueError):
            pass
    return n


def detect() -> Hardware:
    if not has("torch"):
        return Hardware("cpu", 0, [], None)
    import torch

    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return Hardware("cuda", n, [torch.cuda.get_device_name(i) for i in range(n)], torch.__version__)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return Hardware("mps", 1, ["Apple GPU (MPS)"], torch.__version__)
    return Hardware("cpu", 0, [], torch.__version__)


def report() -> str:
    hw = detect()
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    lines = [
        f"os         {platform.system()} {platform.machine()} (python {platform.python_version()})",
        f"torch      {hw.torch_version or 'NOT INSTALLED: pip install -e .[hf] or use a container'}",
        f"device     {hw.device} {', '.join(hw.gpu_names)}".rstrip(),
        f"transformers {'yes' if has('transformers') else 'no'}   datasets {'yes' if has('datasets') else 'no'}",
        f"cpus       {cpu_quota()} usable (of {os.cpu_count()} on host)",
        f"HF cache   {hf_home}",
        f"HF_TOKEN   {'set' if os.environ.get('HF_TOKEN') else 'not set (only needed for gated models)'}",
        f"offline    {'yes' if os.environ.get('HF_HUB_OFFLINE') == '1' else 'no'}",
    ]
    if os.path.exists("/.dockerenv") and hw.device == "cpu" and platform.system() == "Linux":
        lines.append("note       container without GPU; on a Mac install natively to use the Apple GPU (MPS)")
    return "\n".join(lines)
