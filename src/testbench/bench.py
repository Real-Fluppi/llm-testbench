"""Benchmark runner: model x tasks -> one results JSON per task."""
from __future__ import annotations

import hashlib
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
    cache: bool = True       # request-level checkpointing (resume after interruption)
    force: bool = False      # re-run tasks that already have a result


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


def run_key(spec: BenchSpec, task: str, fewshot: int) -> str:
    """Identifies a result: same key = same experiment, so it can be skipped."""
    m = spec.model
    return hashlib.sha256(json.dumps([m.model, m.revision, m.dtype, m.peft, m.chat, m.max_length, task, fewshot,
                                      plan(spec)[1]]).encode()).hexdigest()[:16]


def _done_keys(outdir: Path) -> set[str]:
    keys = set()
    for f in outdir.glob("*.json"):
        try:
            keys.add(json.loads(f.read_text()).get("run_key"))
        except (json.JSONDecodeError, OSError):
            pass
    return keys


def run(spec: BenchSpec, model=None) -> list[Path]:
    from . import tasks as registry

    items, limit = plan(spec)
    tasks = []
    for name, fs in items:
        t = registry.get(name)
        fs = t.default_fewshot if fs is None else fs
        if t.max_fewshot is not None and fs > t.max_fewshot:
            print(f"  {t.name}: supports at most {t.max_fewshot}-shot, using {t.max_fewshot}")
            fs = t.max_fewshot
        tasks.append((t, fs))
    if any(t.unsafe_code for t, _ in tasks):
        if not spec.allow_code:
            raise SystemExit("code tasks execute model-generated code: pass --allow-code "
                             "(and run them in the network-less sandbox container, see README)")
        os.environ["TESTBENCH_ALLOW_CODE"] = "1"
    outdir = Path(spec.out) / slug(spec.model.model)
    outdir.mkdir(parents=True, exist_ok=True)
    done = set() if spec.force else _done_keys(outdir)
    todo = [(t, fs) for t, fs in tasks if run_key(spec, t.name, fs) not in done]
    for t, fs in tasks:
        if (t, fs) not in todo:
            print(f"  {t.name:16} {fs}-shot: result exists, skipped (--force to re-run)")
    if not todo:
        return []                      # nothing to do: the model is never downloaded or loaded
    if limit:
        print(f"note: limit={limit} -> subset scores, NOT comparable to published full-set numbers")
    own = model is None
    if own:
        from .model import HFModel

        model = HFModel(spec.model)
    if spec.cache and hasattr(model, "fingerprint"):
        from .cache import CachedModel

        model = CachedModel(model, Path(spec.out) / ".cache" / f"{slug(spec.model.model)}.sqlite")
    print(f"model {spec.model.model} on {model.device} (batch {model.batch_size}, max_len {model.max_length})")
    written = []
    try:
        for task, fs in todo:
            t0 = time.time()
            o = task.evaluate(model, fs, limit, spec.log_samples)
            dt = time.time() - t0
            prim = o.metrics.get(task.primary, float("nan"))
            se = o.metrics.get(f"{task.primary}_stderr", float("nan"))
            print(f"  {task.name:16} {fs}-shot n={o.n:<6} {task.primary}={prim:.4f} ±{se:.4f}  ({dt:.0f}s)")
            ts = time.strftime("%Y%m%dT%H%M%S")
            rec = {
                "model": spec.model.model, "revision": spec.model.revision,
                "commit": getattr(model, "commit", None), "task": task.name, "fewshot": fs,
                "limit": limit, "n": o.n, "primary": task.primary, "run_key": run_key(spec, task.name, fs),
                "metrics": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in o.metrics.items()},
                "config": {**asdict(spec.model), "device": model.device, "batch_size": model.batch_size},
                "env": {"testbench": __version__, "python": platform.python_version(),
                        "platform": platform.platform(), "torch": _ver("torch"), "transformers": _ver("transformers")},
                "seconds": round(dt, 1), "timestamp": ts,
            }
            f = outdir / f"{task.name}_{ts}.json"
            f.write_text(json.dumps(rec, indent=2))
            if o.samples:
                with (outdir / f"{task.name}_{ts}.samples.jsonl").open("w") as fh:
                    for s in o.samples:
                        fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            written.append(f)
        if hasattr(model, "hits"):
            print(f"  cache: {model.hits} reused, {model.misses} computed")
    finally:
        if hasattr(model, "close"):
            model.close()
        if own:
            release(model)
    return written


def release(model) -> None:
    """Free model memory before the next model of a sweep is loaded."""
    import gc

    inner = getattr(model, "inner", model)
    torch = getattr(inner, "torch", None)
    del inner.model
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_plan(path: str) -> list[dict]:
    """Sweep plan (TOML): [defaults] + [[model]] tables. Every key of a bench run is allowed in both."""
    cfg = tomllib.loads(Path(path).read_text())
    base = cfg.get("defaults", {})
    runs = [{**base, **m} for m in cfg.get("model", [])]
    if not runs:
        raise SystemExit(f"{path}: no [[model]] entries")
    for r in runs:
        if "id" not in r:
            raise SystemExit(f"{path}: every [[model]] needs an id")
    return runs


def shard(runs: list, spec: str | None) -> list:
    """'i/n' -> every n-th run starting at i (0-based). For parallel machines / Kubernetes indexed Jobs."""
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"--shard {spec}: need 0 <= i < n")
    return runs[i::n]


def spec_from(run: dict, out: str) -> BenchSpec:
    mkeys = {f for f in ModelConfig.__dataclass_fields__} - {"model"}
    model = ModelConfig(model=run["id"], **{k: v for k, v in run.items() if k in mkeys})
    tasks = run.get("tasks", [])
    return BenchSpec(model=model, preset=run.get("preset", "quick"),
                     tasks=tasks.split(",") if isinstance(tasks, str) else list(tasks),
                     fewshot=run.get("fewshot"), limit=run.get("limit"), allow_code=run.get("allow_code", False),
                     log_samples=run.get("log_samples", False), out=out, cache=run.get("cache", True),
                     force=run.get("force", False))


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
