"""Prompt evals: behavioural test cases (TOML) run against a model, checked by assertions.

Exit semantics (CLI): 0 all pass, 1 some case failed.
"""
from __future__ import annotations

import json
import re
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr


@dataclass
class Reply:
    text: str
    latency_ms: float


class MockModel:
    """Echo model for wiring tests: replies 'MOCK: <last user message>'."""
    def reply(self, messages, max_new_tokens=256):
        return Reply("MOCK: " + messages[-1]["content"], 0.0)


class HFChat:
    """Chat on top of HFModel (uses the tokenizer's chat template when present)."""
    def __init__(self, model):
        self.m = model

    def reply(self, messages, max_new_tokens=256):
        tok = self.m.tok
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n".join(f"{x['role']}: {x['content']}" for x in messages) + "\nassistant:"
        t0 = time.perf_counter()
        out = self.m.generate([prompt], until=["\nuser:"], max_new_tokens=max_new_tokens)[0]
        return Reply(out.strip(), (time.perf_counter() - t0) * 1000)


# ---------- minimal JSON-schema subset: type, properties, required, items, enum ----------
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
          "integer": int, "number": (int, float)}


def validate(obj, schema, path="$") -> str | None:
    t = schema.get("type")
    if t:
        ok = isinstance(obj, _TYPES[t]) and not (t in ("integer", "number") and isinstance(obj, bool))
        if not ok:
            return f"{path}: expected {t}"
    if "enum" in schema and obj not in schema["enum"]:
        return f"{path}: not in enum"
    if isinstance(obj, dict):
        for k in schema.get("required", []):
            if k not in obj:
                return f"{path}: missing '{k}'"
        for k, sub in schema.get("properties", {}).items():
            if k in obj and (e := validate(obj[k], sub, f"{path}.{k}")):
                return e
    if isinstance(obj, list) and "items" in schema:
        for i, x in enumerate(obj):
            if e := validate(x, schema["items"], f"{path}[{i}]"):
                return e
    return None


def extract_json(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    text = (m.group(1) if m else text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


JUDGE = ("You are a strict grader.\nCriteria: {criteria}\n\nResponse:\n\"\"\"{response}\"\"\"\n\n"
         'Reply with JSON only: {{"pass": true or false, "reason": "<one sentence>"}}')


def check(a: dict, r: Reply, judge) -> tuple[bool, str]:
    t, text, v = a["type"], r.text, a.get("value")
    norm = (lambda s: s) if a.get("case_sensitive") else str.lower
    if t == "contains":
        return norm(str(v)) in norm(text), f"contains {v!r}"
    if t == "not_contains":
        return norm(str(v)) not in norm(text), f"not_contains {v!r}"
    if t == "equals":
        return norm(text.strip()) == norm(str(v).strip()), f"equals {v!r}"
    if t == "regex":
        return re.search(v, text, 0 if a.get("case_sensitive") else re.I | re.S) is not None, f"regex {v!r}"
    if t == "max_chars":
        return len(text) <= v, f"len {len(text)} <= {v}"
    if t == "latency_ms_max":
        return r.latency_ms <= v, f"latency {r.latency_ms:.0f}ms <= {v}"
    if t in ("json_valid", "json_schema"):
        try:
            obj = extract_json(text)
        except (json.JSONDecodeError, ValueError):
            return False, "invalid JSON"
        if t == "json_valid":
            return True, "valid JSON"
        err = validate(obj, a["schema"])
        return err is None, err or "matches schema"
    if t == "llm_judge":
        out = judge.reply([{"role": "user", "content": JUDGE.format(criteria=a["criteria"], response=text)}], 96)
        try:
            j = extract_json(out.text)
            return bool(j["pass"]), f"judge: {j.get('reason', '')}"
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return False, f"judge reply unparseable: {out.text[:80]!r}"
    raise ValueError(f"unknown assertion type {t!r}")


@dataclass
class CaseResult:
    suite: str
    id: str
    passed: bool
    pass_rate: float
    runs: int
    failures: list[str] = field(default_factory=list)
    sample: str = ""


def load_suite(path) -> dict:
    s = tomllib.loads(Path(path).read_text())
    s.setdefault("name", Path(path).stem)
    ids = [c["id"] for c in s["case"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return s


def messages(c: dict) -> list[dict]:
    if "messages" in c:
        return c["messages"]
    return ([{"role": "system", "content": c["system"]}] if c.get("system") else []) + \
        [{"role": "user", "content": c["prompt"]}]


def run_suite(suite: dict, model, judge) -> list[CaseResult]:
    res = []
    max_tok = suite.get("max_new_tokens", 256)
    for c in suite["case"]:
        n, need, ok, fails, sample = c.get("repeat", 1), c.get("min_pass_rate", 1.0), 0, [], ""
        for i in range(n):   # greedy decoding: repeats only matter for non-deterministic backends
            r = model.reply(messages(c), c.get("max_new_tokens", max_tok))
            sample = sample or r.text
            bad = [m for a in c["assert"] for good, m in [check(a, r, judge)] if not good]
            fails += [f"run {i + 1}: {m}" for m in bad]
            ok += not bad
        res.append(CaseResult(suite["name"], c["id"], ok / n >= need, ok / n, n, fails[:10], sample[:300]))
    return res


def console(results: list[CaseResult]) -> str:
    out = []
    for r in results:
        out.append(f"[{'PASS' if r.passed else 'FAIL'}] {r.suite}/{r.id}  {r.pass_rate:.0%} of {r.runs}")
        out += [f"       - {f}" for f in r.failures[:3]]
    out.append(f"\n{sum(r.passed for r in results)}/{len(results)} passed")
    return "\n".join(out)


def write(results: list[CaseResult], out, meta: dict) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"meta": meta, "results": [r.__dict__ for r in results]}, indent=2))
    cases = []
    for r in results:
        body = ""
        if not r.passed:
            msg = escape("; ".join(r.failures[:3]))
            body = f"<failure message={quoteattr(msg[:200])}>{msg}</failure>"
        cases.append(f"<testcase classname={quoteattr(r.suite)} name={quoteattr(r.id)}>{body}</testcase>")
    fails = sum(not r.passed for r in results)
    (out / "junit.xml").write_text(f'<?xml version="1.0"?><testsuite name="testbench" tests="{len(results)}" '
                                   f'failures="{fails}">' + "".join(cases) + "</testsuite>")
