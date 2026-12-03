"""Benchmark runner: model x tasks -> one results JSON per task."""
from __future__ import annotations

import json
import math
import os
import platform
import re
import time
import tomllib
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from pathlib import Path

from . import __version__
from .model import ModelConfig


def load_presets() -> dict:
    return tomllib.loads(files("testbench").joinpath("data/presets.toml").read_text())


@dataclass
class BenchSpec:
    model: ModelConfig
    preset: str | None = "quick"
    tasks: list[str] = field(default_factory=list)
    fewshot: int | None = None
    limit: float | None = None
    allow_code: bool = False
    log_samples: bool = False
    out: str = "reports/bench"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", s).strip("_")


def plan(spec: BenchSpec) -> tuple[list[tuple[str, int | None]], float | None]:
    """-> [(task, fewshot or None=default)], limit"""
    if spec.tasks:
        return [(t, spec.fewshot) for t in spec.tasks], spec.limit
    presets = load_presets()
    if spec.preset not in presets:
        raise SystemExit(f"unknown preset {spec.preset!r}; have: {', '.join(presets)}")
    p = presets[spec.preset]
    return [(t["task"], t.get("fewshot")) for t in p["tasks"]], spec.limit if spec.limit is not None else p.get("limit")


def run(spec: BenchSpec, model=None) -> list[Path]:
    from . import tasks as registry
    from .model import HFModel

    items, limit = plan(spec)
    tasks = [(registry.get(n), fs) for n, fs in items]
    if any(t.unsafe_code for t, _ in tasks):
        if not spec.allow_code:
            raise SystemExit("code tasks execute model-generated code: pass --allow-code "
                             "(and run them in the network-less sandbox container, see README)")
        os.environ["TESTBENCH_ALLOW_CODE"] = "1"
    if limit:
        print(f"note: limit={limit} -> subset scores, NOT comparable to published full-set numbers")
    model = model or HFModel(spec.model)
    print(f"model {spec.model.model} on {model.device} (batch {model.batch_size}, max_len {model.max_length})")
    outdir = Path(spec.out) / slug(spec.model.model)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for task, fs in tasks:
        fs = task.default_fewshot if fs is None else fs
        if task.max_fewshot is not None and fs > task.max_fewshot:
            print(f"  {task.name}: supports at most {task.max_fewshot}-shot, using {task.max_fewshot}")
            fs = task.max_fewshot
        t0 = time.time()
        o = task.evaluate(model, fs, limit, spec.log_samples)
        dt = time.time() - t0
        prim = o.metrics.get(task.primary, float("nan"))
        se = o.metrics.get(f"{task.primary}_stderr", float("nan"))
        print(f"  {task.name:16} {fs}-shot n={o.n:<6} {task.primary}={prim:.4f} ±{se:.4f}  ({dt:.0f}s)")
        ts = time.strftime("%Y%m%dT%H%M%S")
        rec = {
            "model": spec.model.model, "revision": spec.model.revision, "task": task.name, "fewshot": fs,
            "limit": limit, "n": o.n, "primary": task.primary,
            "metrics": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in o.metrics.items()},
            "config": {**asdict(spec.model), "device": model.device, "batch_size": model.batch_size},
            "env": {"testbench": __version__, "python": platform.python_version(), "platform": platform.platform(),
                    "torch": _ver("torch"), "transformers": _ver("transformers")},
            "seconds": round(dt, 1), "timestamp": ts,
        }
        f = outdir / f"{task.name}_{ts}.json"
        f.write_text(json.dumps(rec, indent=2))
        if o.samples:
            with (outdir / f"{task.name}_{ts}.samples.jsonl").open("w") as fh:
                for s in o.samples:
                    fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        written.append(f)
    return written


def _ver(m):
    try:
        from importlib.metadata import version
        return version(m)
    except Exception:
        return None


def fetch(spec: BenchSpec, mirror: str | None = None) -> None:
    """Download model + all task data into the HF cache; optionally export a portable JSONL mirror."""
    from . import data, tasks as registry

    m = spec.model
    if not Path(m.model).exists():
        from huggingface_hub import snapshot_download

        print(f"model  {m.model}@{m.revision or 'main'}")
        snapshot_download(m.model, revision=m.revision, token=os.environ.get("HF_TOKEN"),
                          ignore_patterns=["original/*", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5"])
        if m.peft and not Path(m.peft).exists():
            snapshot_download(m.peft, token=os.environ.get("HF_TOKEN"))
    items, _ = plan(spec)
    for name, _ in items:
        for path, cfg, split in registry.get(name).sources:
            rows = data.export(path, cfg, split, mirror) if mirror else len(data.load(path, cfg, split))
            print(f"data   {path} {cfg or ''} {split}: {rows}")
