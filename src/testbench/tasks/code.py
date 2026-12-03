"""HumanEval and MBPP: pass@1 with greedy decoding; programs run in the sandbox."""
from __future__ import annotations

import os

from .. import sandbox
from .base import GenerationTask, load


class CodeTask(GenerationTask):
    kind, unsafe_code, primary = "code", True, "pass@1"

    def program(self, doc, completion) -> str: ...

    def score_all(self, docs, outs):
        if os.environ.get("TESTBENCH_ALLOW_CODE") != "1":
            raise SystemExit(f"{self.name} executes model-generated code: re-run with --allow-code")
        res = sandbox.run_many([self.program(d, o) for d, o in zip(docs, outs)])
        return [{"pass@1": float(ok)} for ok, _ in res]


class HumanEval(CodeTask):
    name, default_fewshot, max_fewshot = "humaneval", 0, 0
    until = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
    max_new_tokens = 1024
    sources = [("openai/openai_humaneval", None, "test")]

    def eval_docs(self):
        return load("openai/openai_humaneval", None, "test")

    def text(self, d):
        return d["prompt"]

    def program(self, d, completion):
        return f"{d['prompt']}{completion}\n\n{d['test']}\ncheck({d['entry_point']})\n"


class MBPP(CodeTask):
    name, default_fewshot, max_fewshot = "mbpp", 3, 3
    until = ["[DONE]"]
    target_delimiter = ""
    sources = [("google-research-datasets/mbpp", "full", "test"), ("google-research-datasets/mbpp", "full", "prompt")]

    def eval_docs(self):
        return load("google-research-datasets/mbpp", "full", "test")

    def fewshot_examples(self, k, rng, doc):
        if not hasattr(self, "_shots"):  # the reference 3 shots: task ids 2, 3, 4 of the 'prompt' split
            rows = {r["task_id"]: r for r in load("google-research-datasets/mbpp", "full", "prompt")}
            self._shots = [rows[i] for i in (2, 3, 4) if i in rows]
        return self._shots[:k]

    def text(self, d):
        t = d["test_list"]
        return (f"You are an expert Python programmer, and here is your task: {d['text']} "
                f"Your code should pass these tests:\n\n{t[0]}\n{t[1]}\n{t[2]}\n[BEGIN]\n")

    def fewshot_target(self, d):
        return f"{d['code']}\n[DONE]"

    def program(self, d, completion):
        return completion + "\n" + "\n".join(d["test_list"]) + "\n"
