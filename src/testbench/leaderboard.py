"""Aggregate results JSON files into a model x task leaderboard (markdown, CSV, JSON)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path


def collect(root: str | Path) -> list[dict]:
    latest: dict[tuple, dict] = {}
    for f in sorted(Path(root).rglob("*.json")):
        if f.name.startswith("leaderboard"):
            continue
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if not {"model", "task", "metrics", "primary"} <= d.keys():
            continue
        key = (d["model"], d.get("revision") or "", d["task"])
        if key not in latest or d["timestamp"] >= latest[key]["timestamp"]:
            latest[key] = d
    return list(latest.values())


def table(rows: list[dict]) -> tuple[str, str]:
    tasks = sorted({r["task"] for r in rows})
    prim = {r["task"]: r["primary"] for r in rows}
    models = sorted({(r["model"], r.get("revision") or "") for r in rows})
    get = {(r["model"], r.get("revision") or "", r["task"]): r for r in rows}
    head = ["model", *[f"{t} ({prim[t]})" for t in tasks], "avg"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(head)
    for m, rev in models:
        recs = [get.get((m, rev, t)) for t in tasks]
        vals = [r["metrics"].get(r["primary"]) if r else None for r in recs]
        nums = [v for v in vals if v is not None]
        limited = any(r and r.get("limit") for r in recs)
        name = m + (f"@{rev}" if rev else "") + (" *" if limited else "")
        cells = [f"{v * 100:.1f}" if v is not None else "-" for v in vals]
        avg = f"{sum(nums) / len(nums) * 100:.1f}" if nums else "-"
        md.append("| " + " | ".join([name, *cells, avg]) + " |")
        w.writerow([name, *cells, avg])
    if any(r.get("limit") for r in rows):
        md.append("\n\\* subset run (--limit): not comparable to published numbers")
    return "\n".join(md), buf.getvalue()


def write(root: str | Path) -> str:
    rows = collect(root)
    if not rows:
        return f"no results under {root}"
    md, csv_text = table(rows)
    root = Path(root)
    (root / "leaderboard.md").write_text(md + "\n")
    (root / "leaderboard.csv").write_text(csv_text)
    (root / "leaderboard.json").write_text(json.dumps(rows, indent=2))
    return md
