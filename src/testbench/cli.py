from __future__ import annotations

import argparse
import glob
import os
import sys


def _model_cfg(a):
    from .model import ModelConfig

    return ModelConfig(model=a.model, revision=a.revision, dtype=a.dtype, device=a.device,
                       batch_size=a.batch_size, max_length=a.max_length, peft=a.peft,
                       trust_remote_code=a.trust_remote_code, allow_pickle=a.allow_pickle, chat=a.chat)


def _spec(a):
    from .bench import BenchSpec

    return BenchSpec(model=_model_cfg(a), preset=a.preset,
                     tasks=[t for t in (a.tasks or "").split(",") if t], fewshot=a.fewshot,
                     limit=a.limit, allow_code=a.allow_code, log_samples=a.log_samples, out=a.out,
                     cache=not a.no_cache, force=a.force)


def cmd_bench(a):
    from . import bench, leaderboard

    bench.run(_spec(a))
    print("\n" + leaderboard.write(a.out))
    return 0


def cmd_sweep(a):
    from . import bench, leaderboard

    runs = bench.shard(bench.load_plan(a.plan), a.shard)
    print(f"sweep: {len(runs)} model run(s){f' (shard {a.shard})' if a.shard else ''}")
    failed = []
    for i, r in enumerate(runs, 1):
        spec = bench.spec_from(r, a.out)
        print(f"\n[{i}/{len(runs)}] {r['id']}")
        try:
            bench.fetch(spec) if a.fetch else bench.run(spec)
        except Exception as e:  # one broken model must not sink a long sweep
            print(f"  FAILED: {e.__class__.__name__}: {e}")
            failed.append(r["id"])
    if not a.fetch:
        print("\n" + leaderboard.write(a.out))
    if failed:
        print(f"\nfailed: {', '.join(failed)}")
    return 1 if failed else 0


def cmd_fetch(a):
    from . import bench

    bench.fetch(_spec(a), a.mirror)
    return 0


def cmd_report(a):
    from . import leaderboard

    print(leaderboard.write(a.dir))
    return 0


def cmd_doctor(a):
    from . import hardware

    print(hardware.report())
    return 0


def cmd_presets(a):
    from .bench import load_presets

    for name, p in load_presets().items():
        ts = ", ".join(t["task"] + (f" ({t['fewshot']}-shot)" if "fewshot" in t else "") for t in p["tasks"])
        print(f"{name:10} {p['description']}\n{'':10} {ts}")
    from .tasks import REGISTRY

    print(f"\ntasks:     {', '.join(REGISTRY)}, mmlu_<subject>, path/to/custom.toml")
    return 0


def cmd_eval(a):
    from . import evals

    files = sorted(f for pat in a.suites for f in glob.glob(pat))
    if not files:
        sys.exit("no suites matched")
    if a.model == "mock":
        model = judge = evals.MockModel()
    else:
        from .model import HFModel

        model = evals.HFChat(HFModel(_model_cfg(a)))
        judge = model
        if a.judge_model:
            a2 = argparse.Namespace(**{**vars(a), "model": a.judge_model, "peft": None})
            judge = evals.HFChat(HFModel(_model_cfg(a2)))
    results = [r for f in files for r in evals.run_suite(evals.load_suite(f), model, judge)]
    print(evals.console(results))
    evals.write(results, a.out, {"model": a.model, "judge": a.judge_model or a.model})
    return 0 if all(r.passed for r in results) else 1


def _model_args(p):
    p.add_argument("model", help="Hugging Face model id (org/name) or local path")
    p.add_argument("--revision", help="branch/tag/commit; pin a commit for reproducibility")
    p.add_argument("--dtype", default="auto", help="auto | float32 | bfloat16 | float16 (auto = fp32 on CPU)")
    p.add_argument("--device", default="auto", help="auto | cuda | cuda:N | mps | cpu")
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto (8 on GPU, 1 on CPU)")
    p.add_argument("--max-length", type=int, help="context length cap")
    p.add_argument("--peft", help="LoRA/PEFT adapter id or path (needs the peft package)")
    p.add_argument("--trust-remote-code", action="store_true", help="run model code from the Hub (review it first)")
    p.add_argument("--allow-pickle", action="store_true",
                   help="allow legacy .bin (pickle) weights, which can execute code when loaded")
    p.add_argument("--chat", action="store_true", help="wrap prompts in the model's chat template")


def _bench_args(p):
    _model_args(p)
    p.add_argument("--preset", default=os.getenv("TESTBENCH_PRESET", "quick"), help="see `testbench presets`")
    p.add_argument("--tasks", help="comma-separated tasks (overrides --preset)")
    p.add_argument("--fewshot", type=int, help="few-shot count for --tasks (default: per task)")
    p.add_argument("--limit", type=float, help="examples per task (int) or fraction (<1)")
    p.add_argument("--allow-code", action="store_true", help="allow tasks that execute generated code")
    p.add_argument("--log-samples", action="store_true", help="write per-example predictions (jsonl)")
    p.add_argument("--out", default=os.getenv("TESTBENCH_OUT", "reports/bench"))
    p.add_argument("--no-cache", action="store_true", help="disable request checkpointing")
    p.add_argument("--force", action="store_true", help="re-run tasks that already have a result")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="testbench", description="Benchmark and test Hugging Face LLMs anywhere")
    sp = ap.add_subparsers(dest="cmd", required=True)

    b = sp.add_parser("bench", help="benchmark a model on standard tasks")
    _bench_args(b)
    b.set_defaults(fn=cmd_bench)

    f = sp.add_parser("fetch", help="pre-download model + task data (offline / air-gapped use)")
    _bench_args(f)
    f.add_argument("--mirror", help="also export task data as portable JSONL into this directory")
    f.set_defaults(fn=cmd_fetch)

    w = sp.add_parser("sweep", help="run a plan of many models x presets (see plans/example.toml)")
    w.add_argument("plan")
    w.add_argument("--shard", default=os.getenv("TESTBENCH_SHARD"), help="i/n: run every n-th model from i")
    w.add_argument("--fetch", action="store_true", help="only download models and data")
    w.add_argument("--out", default=os.getenv("TESTBENCH_OUT", "reports/bench"))
    w.set_defaults(fn=cmd_sweep)

    r = sp.add_parser("report", help="rebuild the leaderboard from results")
    r.add_argument("dir", nargs="?", default="reports/bench")
    r.set_defaults(fn=cmd_report)

    e = sp.add_parser("eval", help="run TOML prompt-eval suites (model 'mock' = wiring test)")
    e.add_argument("suites", nargs="+")
    _model_args(e)
    e.add_argument("--judge-model", help="model for llm_judge assertions (default: the model under test)")
    e.add_argument("--out", default="reports/evals")
    e.set_defaults(fn=cmd_eval)

    sp.add_parser("doctor", help="show detected hardware and setup").set_defaults(fn=cmd_doctor)
    sp.add_parser("presets", help="list presets and tasks").set_defaults(fn=cmd_presets)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
