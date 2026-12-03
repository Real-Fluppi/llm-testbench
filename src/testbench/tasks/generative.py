"""GSM8K (generation + answer extraction)."""
from __future__ import annotations

import re

from .base import GenerationTask, load

_IGNORE = [r",", r"\$", r"(?s).*#### ", r"\.$"]


def _norm(s: str) -> str:
    for p in _IGNORE:
        s = re.sub(p, "", s)
    return s.strip().lower()


def strict_extract(text: str) -> str:
    m = re.search(r"#### (\-?[0-9\.\,]+)", text)
    return m.group(1) if m else "[invalid]"


def flexible_extract(text: str) -> str:
    ms = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", text)
    if not ms:
        return "[invalid]"
    a, b = ms[-1]
    return a or b


class GSM8K(GenerationTask):
    name, primary, default_fewshot = "gsm8k", "exact_match_strict", 5
    until = ["Question:", "</s>", "<|im_end|>"]
    max_new_tokens = 256
    sources = [("openai/gsm8k", "main", "test"), ("openai/gsm8k", "main", "train")]

    def eval_docs(self):
        return load("openai/gsm8k", "main", "test")

    def fewshot_pool(self):
        if not hasattr(self, "_pool"):
            self._pool = load("openai/gsm8k", "main", "train")
        return self._pool

    def text(self, d):
        return f"Question: {d['question']}\nAnswer:"

    def fewshot_target(self, d):
        return d["answer"]

    def score(self, d, completion):
        gold = _norm(d["answer"])
        return {"exact_match_strict": float(_norm(strict_extract(completion)) == gold),
                "exact_match_flexible": float(_norm(flexible_extract(completion)) == gold)}
