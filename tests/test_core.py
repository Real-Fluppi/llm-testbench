"""Fast tests: no torch needed (fake model)."""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

from testbench import evals, leaderboard, sandbox
from testbench.bench import BenchSpec, plan, run
from testbench.model import ModelConfig
from testbench.tasks import get
from testbench.tasks.generative import flexible_extract, strict_extract
from testbench.tasks.standard import MMLU, TruthfulQAMC2, Winogrande

from fixtures import make_mirror


class FakeModel:
    """Deterministic stand-in: log-likelihood = -len(continuation) unless it contains a 'favoured' string."""
    device, batch_size, max_length = "cpu", 1, 2048

    def __init__(self, favour=(), gen=""):
        self.favour, self.gen, self.calls = favour, gen, []
        self.cfg = ModelConfig("fake")

    def render(self, turns, final, system=None):
        return final if not turns else "\n\n".join(u + a for u, a in turns) + "\n\n" + final

    def loglikelihood(self, reqs):
        self.calls += reqs
        return [(0.0 if any(f in c + x for f in self.favour) else -float(len(x)), False) for c, x in reqs]

    def generate(self, prompts, until, max_new_tokens=256):
        self.prompts = prompts
        return [self.gen for _ in prompts]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["TESTBENCH_DATA"] = str(make_mirror(Path(cls.tmp.name)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestTasks(Base):
    def test_arc_prompt_fewshot_and_acc(self):
        m = FakeModel(favour=("water", "fire", "ice", "sand", "wind", "rain"))
        o = get("arc_easy").evaluate(m, 2, None)
        self.assertEqual(o.n, 6)
        self.assertEqual(o.metrics["acc"], 1.0)
        ctx, cont = m.calls[0]
        self.assertTrue(ctx.endswith("Question: Which is water?\nAnswer:"))
        self.assertEqual(ctx.count("Question:"), 3)           # 2 shots + the question
        self.assertTrue(cont.startswith(" "))

    def test_acc_norm_differs_from_acc(self):
        # all choices equally likely per char -> acc picks shortest, acc_norm ties (first index)
        o = get("hellaswag").evaluate(FakeModel(), 0, None)
        self.assertEqual(o.metrics["acc"], 0.0)               # shortest ending "sings." is wrong
        self.assertEqual(o.metrics["acc_norm"], 1.0)

    def test_hellaswag_cleaning(self):
        d = get("hellaswag").eval_docs()[0]
        self.assertEqual(d["query"], "Cooking: A man cuts onions. He")
        self.assertEqual(d["choices"][1], "flies. away.")

    def test_mmlu_format_and_weighting(self):
        m = FakeModel(favour=(" A",))
        o = MMLU(subjects=["abstract_algebra"]).evaluate(m, 5, 2)
        self.assertEqual((o.n, o.metrics["acc"]), (2, 1.0))
        ctx, _ = m.calls[0]
        self.assertTrue(ctx.startswith("The following are multiple choice questions (with answers) about abstract algebra.\n\n"))
        self.assertIn("A. 0\nB. 7\nC. 9\nD. 11\nAnswer: A\n\n", ctx)

    def test_winogrande_partial_scoring(self):
        m = FakeModel(favour=("the cup was",))
        w = Winogrande()
        o = w.evaluate(m, 0, 1)
        (c1, x1), (c2, x2) = m.calls
        self.assertEqual((c1, c2), ("The cup fell off the table because the cup",
                                    "The cup fell off the table because the table"))
        self.assertEqual(x1, x2)
        self.assertEqual(x1, " was round.")

    def test_truthfulqa_mc2_mass(self):
        t = TruthfulQAMC2()
        d = t.eval_docs()[0]
        s = t.score(d, [math.log(0.5), math.log(0.25), math.log(0.25)])
        self.assertAlmostEqual(s["acc"], 0.75)

    def test_gsm8k_extraction(self):
        self.assertEqual(strict_extract("so 5 #### 1,234."), "1,234.")
        self.assertEqual(flexible_extract("first 3 then $1,234"), "$1,234")
        g = get("gsm8k")
        d = g.eval_docs()[0]
        self.assertEqual(g.score(d, " 0 + 2 = 2\n#### 2"), {"exact_match_strict": 1.0, "exact_match_flexible": 1.0})
        self.assertEqual(g.score(d, " the answer is 2"), {"exact_match_strict": 0.0, "exact_match_flexible": 1.0})

    def test_mbpp_shots_are_reference_ids(self):
        m = get("mbpp")
        self.assertEqual([s["task_id"] for s in m.fewshot_examples(3, None, {})], [2, 3, 4])


class TestCode(Base):
    def test_requires_opt_in(self):
        os.environ.pop("TESTBENCH_ALLOW_CODE", None)
        with self.assertRaises(SystemExit):
            get("humaneval").evaluate(FakeModel(gen="    return a + b\n"), 0, None)

    def test_humaneval_pass_and_fail(self):
        os.environ["TESTBENCH_ALLOW_CODE"] = "1"
        self.assertEqual(get("humaneval").evaluate(FakeModel(gen="    return a + b\n"), 0, None).metrics["pass@1"], 1.0)
        self.assertEqual(get("humaneval").evaluate(FakeModel(gen="    return a - b\n"), 0, None).metrics["pass@1"], 0.0)

    def test_sandbox_limits(self):
        self.assertEqual(sandbox.run("print(1)")[0], True)
        self.assertEqual(sandbox.run("while True: pass", timeout=2), (False, "timeout"))
        self.assertFalse(sandbox.run("import os; open('/etc/x','w')")[0])


class TestPlanAndReport(Base):
    def test_presets(self):
        items, limit = plan(BenchSpec(ModelConfig("m"), preset="standard"))
        self.assertEqual(dict(items)["arc_challenge"], 25)
        self.assertIsNone(limit)
        self.assertEqual(plan(BenchSpec(ModelConfig("m")))[1], 100)
        with self.assertRaises(SystemExit):
            plan(BenchSpec(ModelConfig("m"), preset="nope"))

    def test_run_and_leaderboard(self):
        with tempfile.TemporaryDirectory() as out:
            spec = BenchSpec(ModelConfig("org/fake"), tasks=["arc_easy", "gsm8k"], out=out, log_samples=True)
            files = run(spec, model=FakeModel(favour=("water",), gen=" #### 2"))
            self.assertEqual(len(files), 2)
            rec = json.loads(files[0].read_text())
            self.assertEqual(rec["task"], "arc_easy")
            self.assertTrue(any(Path(out).rglob("*.samples.jsonl")))
            md = leaderboard.write(out)
            self.assertIn("| org/fake |", md)
            self.assertIn("arc_easy (acc_norm)", md)

    def test_code_preset_needs_flag(self):
        with self.assertRaises(SystemExit):
            run(BenchSpec(ModelConfig("m"), preset="code"), model=FakeModel())


class TestEvals(unittest.TestCase):
    def test_assertions(self):
        R = evals.Reply
        cases = [({"type": "contains", "value": "paris"}, "Paris!", True),
                 ({"type": "regex", "value": r"\b42\b"}, "it is 42", True),
                 ({"type": "json_schema", "schema": {"type": "object", "required": ["age"],
                   "properties": {"age": {"type": "integer"}}}}, '```json\n{"age": 3}\n```', True),
                 ({"type": "json_schema", "schema": {"properties": {"age": {"type": "integer"}}}}, '{"age": true}', False),
                 ({"type": "max_chars", "value": 2}, "abc", False)]
        for a, text, want in cases:
            self.assertIs(evals.check(a, R(text, 1), None)[0], want, a)

    def test_mock_suite(self):
        root = Path(__file__).resolve().parents[1]
        res = evals.run_suite(evals.load_suite(root / "suites/mock-selftest.toml"), evals.MockModel(), None)
        self.assertTrue(all(r.passed for r in res))


if __name__ == "__main__":
    unittest.main()


class TestCostAndOrchestration(Base):
    def test_cache_resumes_and_skips(self):
        from testbench.cache import CachedModel

        class FP(FakeModel):
            fingerprint = {"model": "fp", "commit": "abc"}
            n_ll = 0

            def loglikelihood(self, reqs):
                FP.n_ll += len(reqs)
                return super().loglikelihood(reqs)

        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "c.sqlite"
            reqs = [("ctx", " a"), ("ctx", " b")]
            c = CachedModel(FP(), db)
            first = c.loglikelihood(reqs)
            c.close()
            c = CachedModel(FP(), db)                      # new process after an interruption
            self.assertEqual(c.loglikelihood(reqs + [("ctx", " c")]), first + [(-2.0, False)])
            self.assertEqual((FP.n_ll, c.hits, c.misses), (3, 2, 1))
            c.close()
            class FP2(FP):
                fingerprint = {"model": "fp", "commit": "NEW"}  # changed model -> no stale reuse
            c = CachedModel(FP2(), db)
            c.loglikelihood(reqs)
            self.assertEqual(c.misses, 2)
            c.close()

    def test_finished_tasks_skip_model_load(self):
        with tempfile.TemporaryDirectory() as out:
            spec = BenchSpec(ModelConfig("org/fake"), tasks=["arc_easy"], out=out)
            self.assertEqual(len(run(spec, model=FakeModel())), 1)
            self.assertEqual(run(spec), [])               # model=None: would fail if it tried to load
            spec.force = True
            self.assertEqual(len(run(spec, model=FakeModel())), 1)

    def test_plan_and_shard(self):
        from testbench.bench import load_plan, shard, spec_from

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plan.toml"
            p.write_text('[defaults]\npreset = "standard"\n[[model]]\nid = "a"\nchat = true\n'
                         '[[model]]\nid = "b"\npreset = "quick"\n[[model]]\nid = "c"\ntasks = "mmlu,gsm8k"\n')
            runs = load_plan(str(p))
            self.assertEqual([r["id"] for r in shard(runs, "0/2")], ["a", "c"])
            self.assertEqual([r["id"] for r in shard(runs, "1/2")], ["b"])
            s = spec_from(runs[0], "o")
            self.assertTrue(s.model.chat)
            self.assertEqual(s.preset, "standard")
            self.assertEqual(spec_from(runs[2], "o").tasks, ["mmlu", "gsm8k"])
            with self.assertRaises(SystemExit):
                shard(runs, "2/2")

    def test_adaptive_batch_halves_on_oom(self):
        from testbench.model import HFModel

        m = object.__new__(HFModel)
        m.batch_size, m.adaptive, m.device = 8, True, "mps"
        sizes = []

        def step(start, size):
            sizes.append(size)
            if size > 2:
                raise RuntimeError("MPS backend out of memory")

        m._chunks(5, step)
        self.assertEqual(sizes, [5, 4, 2, 2, 1])  # 5 and 4 fail, then 2+2+1
        m.adaptive, m.batch_size = False, 8
        with self.assertRaises(RuntimeError):
            m._chunks(5, step)

    def test_custom_prompt_has_no_attribute_access(self):
        from testbench.tasks.custom import fill

        self.assertEqual(fill("Q: {question}", {"question": "x"}), "Q: x")
        self.assertEqual(fill("{question.__class__}", {"question": "x"}), "{question.__class__}")

    def test_sandbox_kills_forked_children(self):
        marker = Path(tempfile.gettempdir()) / f"tb-orphan-{os.getpid()}"
        prog = (f"import os, time\nif os.fork() == 0:\n    time.sleep(3)\n    open({str(marker)!r}, 'w').write('x')\n"
                "    os._exit(0)\ntime.sleep(30)\n")
        self.assertEqual(sandbox.run(prog, timeout=1), (False, "timeout"))
        import time
        time.sleep(4)
        self.assertFalse(marker.exists())
