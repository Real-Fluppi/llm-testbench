"""User-defined tasks from a TOML file + JSONL data (works fully offline).

name = "my_task"
type = "multiple_choice"            # or "generate"
data = "path/to/data.jsonl"         # relative to the TOML file
prompt = "Question: {question}\\nAnswer:"
choices = "choices"                 # MC: field holding the list of options
label = "label"                     # MC: field holding the correct index
target = "answer"                   # generate: field with the expected answer (exact match)
until = ["\\n"]                     # generate: stop strings
fewshot = 0
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

from .base import GenerationTask, MultipleChoiceTask, load


_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def fill(template: str, doc: dict) -> str:
    """{field} substitution only: no attribute/index access as str.format would allow."""
    return _FIELD.sub(lambda m: str(doc[m.group(1)]), template)


def from_file(path: str):
    p = Path(path)
    cfg = tomllib.loads(p.read_text())
    data = str((p.parent / cfg["data"]).resolve())
    base = MultipleChoiceTask if cfg["type"] == "multiple_choice" else GenerationTask

    class Custom(base):
        name = cfg["name"]
        default_fewshot = cfg.get("fewshot", 0)
        primary = "acc" if base is MultipleChoiceTask else "exact_match"
        until = cfg.get("until", ["\n"])
        max_new_tokens = cfg.get("max_new_tokens", 64)
        sources = []

        def eval_docs(self):
            return load(data, None, "test")

        def fewshot_pool(self):
            return self.eval_docs()

        def text(self, d):
            return fill(cfg["prompt"], d)

        def choices(self, d):
            return list(d[cfg.get("choices", "choices")])

        def gold(self, d):
            return int(d[cfg.get("label", "label")])

        def fewshot_target(self, d):
            if base is MultipleChoiceTask:
                return self.choices(d)[self.gold(d)]
            return str(d[cfg.get("target", "answer")])

        def score(self, d, out):
            if base is MultipleChoiceTask:
                return MultipleChoiceTask.score(self, d, out)
            return {"exact_match": float(out.strip() == str(d[cfg.get("target", "answer")]).strip())}

    return Custom()
