"""Request-level result cache (SQLite, stdlib).

Every scored request is checkpointed, so an interrupted run (spot/preemptible instance, Ctrl-C, OOM-kill)
resumes where it stopped, and re-running a finished benchmark costs nothing. Keys include the model's
resolved commit, dtype, adapter and context length, so a changed model never reuses stale results.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

BLOCK = 256   # requests per checkpoint


class CachedModel:
    def __init__(self, inner, path: str | Path):
        self.inner = inner
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self.salt = json.dumps(inner.fingerprint, sort_keys=True)
        self.hits = self.misses = 0

    def __getattr__(self, name):          # render, device, batch_size, tok, cfg, ...
        return getattr(self.inner, name)

    def _key(self, kind: str, payload) -> str:
        return hashlib.sha256(json.dumps([self.salt, kind, payload]).encode()).hexdigest()

    def _run(self, kind, items, keyfn, compute):
        keys = [self._key(kind, keyfn(x)) for x in items]
        found = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT k, v FROM r WHERE k IN ({','.join('?' * len(chunk))})"
            found.update(dict(self.db.execute(q, chunk).fetchall()))
        todo = [i for i, k in enumerate(keys) if k not in found]
        self.hits += len(items) - len(todo)
        self.misses += len(todo)
        for b in range(0, len(todo), BLOCK):
            idx = todo[b:b + BLOCK]
            res = compute([items[i] for i in idx])
            rows = [(keys[i], json.dumps(r)) for i, r in zip(idx, res)]
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO r VALUES (?, ?)", rows)
            found.update(rows)
        return [json.loads(found[k]) for k in keys]

    def loglikelihood(self, requests):
        res = self._run("ll", requests, list, self.inner.loglikelihood)
        return [(float(a), bool(b)) for a, b in res]

    def generate(self, prompts, until, max_new_tokens=256):
        return self._run("gen", prompts, lambda p: [p, until, max_new_tokens],
                         lambda ps: self.inner.generate(ps, until, max_new_tokens))

    def close(self):
        self.db.close()
