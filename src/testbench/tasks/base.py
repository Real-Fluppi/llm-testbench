"""Task protocol and the shared multiple-choice / generation evaluation loops."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .. import data

SEED = 1234
FEWSHOT_SEP = "\n\n"


@dataclass
class Outcome:
    metrics: dict[str, float]          # aggregated, plus <metric>_stderr
    n: int
    samples: list[dict] = field(default_factory=list)


def mean_stderr(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(values) / n
    if n < 2:
        return m, float("nan")
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return m, math.sqrt(var / n)


def aggregate(per_doc: list[dict[str, float]]) -> dict[str, float]:
    out = {}
    for k in per_doc[0] if per_doc else []:
        m, se = mean_stderr([d[k] for d in per_doc])
        out[k], out[f"{k}_stderr"] = m, se
    return out


def apply_limit(docs: list, limit: float | None) -> list:
    if not limit:
        return docs
    n = int(limit) if limit >= 1 else max(1, int(len(docs) * limit))
    return docs[:n]


class Task:
    name: str = ""
    kind: str = "mc"                   # mc | gen | code
    default_fewshot: int = 0
    max_fewshot: int | None = None     # None = unbounded (random sample from the pool)
    primary: str = "acc"
    unsafe_code: bool = False
    # (path, config, split) of every dataset split the task needs; used by `fetch`
    sources: list[tuple[str, str | None, str]] = []

    def eval_docs(self) -> list[dict]:
        raise NotImplementedError

    def fewshot_pool(self) -> list[dict]:
        return []

    def fewshot_examples(self, k: int, rng: random.Random, doc: dict) -> list[dict]:
        if k == 0:
            return []
        pool = [d for d in self.fewshot_pool() if d is not doc]
        if len(pool) < k:
            raise ValueError(f"{self.name}: {k}-shot requested but only {len(pool)} fewshot docs")
        return rng.sample(pool, k)

    def description(self, doc: dict) -> str:
        return ""

    def evaluate(self, model, fewshot: int, limit: float | None, log_samples: bool = False) -> Outcome:
        raise NotImplementedError


def load(path, name, split):
    return data.load(path, name, split)


class MultipleChoiceTask(Task):
    """Score each choice by log p(" " + choice | prompt). acc = argmax ll, acc_norm = argmax ll/len(choice)."""
    kind = "mc"
    delimiter = " "
    metrics = ("acc", "acc_norm")

    def text(self, doc) -> str: ...
    def choices(self, doc) -> list[str]: ...
    def gold(self, doc) -> int: ...

    def fewshot_target(self, doc) -> str:
        return self.choices(doc)[self.gold(doc)]

    def prompt(self, model, doc, shots) -> str:
        turns = [(self.text(s), self.delimiter + self.fewshot_target(s)) for s in shots]
        return self.description(doc) + model.render(turns, self.text(doc))

    def requests(self, ctx: str, doc) -> list[tuple[str, str]]:
        return [(ctx, self.delimiter + c) for c in self.choices(doc)]

    def score(self, doc, lls: list[float]) -> dict[str, float]:
        g = self.gold(doc)
        res = {"acc": float(max(range(len(lls)), key=lls.__getitem__) == g)}
        if "acc_norm" in self.metrics:
            norm = [ll / max(len(c), 1) for ll, c in zip(lls, self.choices(doc))]
            res["acc_norm"] = float(max(range(len(norm)), key=norm.__getitem__) == g)
        return res

    def evaluate(self, model, fewshot, limit, log_samples=False) -> Outcome:
        rng = random.Random(SEED)
        docs = apply_limit(self.eval_docs(), limit)
        reqs, spans, ctxs = [], [], []
        for d in docs:
            ctx = self.prompt(model, d, self.fewshot_examples(fewshot, rng, d))
            r = self.requests(ctx, d)
            spans.append((len(reqs), len(reqs) + len(r)))
            reqs += r
            ctxs.append(ctx)
        lls = [ll for ll, _ in model.loglikelihood(reqs)]
        per_doc, samples = [], []
        for d, (a, b), ctx in zip(docs, spans, ctxs):
            s = self.score(d, lls[a:b])
            per_doc.append(s)
            if log_samples:
                samples.append({"prompt": ctx[-2000:], "choices": self.choices(d), "gold": self.gold(d),
                                "loglikelihoods": lls[a:b], **s})
        return Outcome(aggregate(per_doc), len(docs), samples)


class GenerationTask(Task):
    kind = "gen"
    until: list[str] = ["\n\n"]
    max_new_tokens = 256
    target_delimiter = " "

    def text(self, doc) -> str: ...
    def fewshot_target(self, doc) -> str: ...
    def score(self, doc, completion: str) -> dict[str, float]: ...

    def prompt(self, model, doc, shots) -> str:
        turns = [(self.text(s), self.target_delimiter + self.fewshot_target(s)) for s in shots]
        return self.description(doc) + model.render(turns, self.text(doc))

    def evaluate(self, model, fewshot, limit, log_samples=False) -> Outcome:
        rng = random.Random(SEED)
        docs = apply_limit(self.eval_docs(), limit)
        prompts = [self.prompt(model, d, self.fewshot_examples(fewshot, rng, d)) for d in docs]
        outs = model.generate(prompts, self.until, self.max_new_tokens)
        per_doc = self.score_all(docs, outs)
        samples = [{"prompt": p[-2000:], "completion": o, **s}
                   for p, o, s in zip(prompts, outs, per_doc)] if log_samples else []
        return Outcome(aggregate(per_doc), len(docs), samples)

    def score_all(self, docs, outs) -> list[dict[str, float]]:
        return [self.score(d, o) for d, o in zip(docs, outs)]
