from __future__ import annotations

from .base import Task
from .code import MBPP, HumanEval
from .generative import GSM8K
from .standard import MMLU, ARCChallenge, ARCEasy, HellaSwag, MMLUSubject, TruthfulQAMC2, Winogrande, MMLU_SUBJECTS

REGISTRY = {c.name: c for c in (ARCEasy, ARCChallenge, HellaSwag, MMLU, Winogrande, TruthfulQAMC2,
                                GSM8K, HumanEval, MBPP)}


def get(name: str) -> Task:
    """Task by name, `mmlu_<subject>`, or a custom task TOML path."""
    if name.endswith(".toml"):
        from .custom import from_file

        return from_file(name)
    if name in REGISTRY:
        return REGISTRY[name]()
    if name.startswith("mmlu_") and name[5:] in MMLU_SUBJECTS:
        return MMLUSubject(name[5:])
    raise SystemExit(f"unknown task {name!r}; available: {', '.join(REGISTRY)}, mmlu_<subject>, <file>.toml")
