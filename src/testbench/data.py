"""Dataset access. Hugging Face Hub by default; a local JSONL mirror for air-gapped machines.

Mirror layout: $TESTBENCH_DATA/<dataset path>/<config or _>/<split>.jsonl
Create it with `testbench fetch ... --mirror DIR`, copy DIR anywhere, set TESTBENCH_DATA=DIR.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _mirror_file(root: str | os.PathLike, path: str, name: str | None, split: str) -> Path:
    return Path(root) / path / (name or "_") / f"{split}.jsonl"


def load(path: str, name: str | None, split: str) -> list[dict]:
    root = os.environ.get("TESTBENCH_DATA")
    if root:
        f = _mirror_file(root, path, name, split)
        if f.exists():
            return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    if path.endswith(".jsonl") and Path(path).exists():          # custom local task data
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    from datasets import load_dataset

    return list(load_dataset(path, name, split=split, token=os.environ.get("HF_TOKEN")))


def export(path: str, name: str | None, split: str, root: str | os.PathLike) -> Path:
    f = _mirror_file(root, path, name, split)
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("w") as fh:
        for row in load(path, name, split):
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return f
