"""End-to-end with a real (tiny, random) HF model through transformers. Needs the [hf] extra; offline."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fixtures import ROOT, make_mirror, make_tiny_model, offline_env

HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers"))


@unittest.skipUnless(HAS_HF, "needs the [hf] extra")
class TestE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.model = make_tiny_model(cls.tmp / "tiny")
        cls.env = offline_env(make_mirror(cls.tmp / "mirror"))

    def cli(self, *args):
        p = subprocess.run([sys.executable, "-m", "testbench", *args], env=self.env, cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-3000:])
        return p.stdout

    def test_all_tasks_offline(self):
        out = self.tmp / "bench"
        tasks = "arc_easy,hellaswag,mmlu_abstract_algebra,winogrande,truthfulqa_mc2,gsm8k,humaneval,mbpp"
        stdout = self.cli("bench", str(self.model), "--tasks", tasks, "--fewshot", "1", "--limit", "3",
                          "--allow-code", "--out", str(out), "--log-samples", "--max-length", "1024")
        for t in tasks.split(","):
            self.assertIn(t, stdout)
        md = (out / "leaderboard.md").read_text()
        self.assertIn("*", md)  # limited run is flagged
        recs = [json.loads(f.read_text()) for f in out.rglob("*_2*.json")]
        self.assertEqual(len(recs), 8)
        for r in recs:
            v = r["metrics"][r["primary"]]
            self.assertTrue(0.0 <= v <= 1.0, r)

    def test_batching(self):
        self.cli("bench", str(self.model), "--tasks", "arc_easy", "--limit", "4", "--batch-size", "3",
                 "--out", str(self.tmp / "b2"))

    def test_custom_task(self):
        self.cli("bench", str(self.model), "--tasks", "tests/fixtures/tiny_task.toml", "--out", str(self.tmp / "b3"))

    def test_prompt_eval_with_hf_model(self):
        # random model fails the assertions; we only check that the pipeline runs and reports
        p = subprocess.run([sys.executable, "-m", "testbench", "eval", "suites/mock-selftest.toml",
                            str(self.model), "--out", str(self.tmp / "ev")], env=self.env, cwd=ROOT,
                           capture_output=True, text=True, timeout=300)
        self.assertIn(p.returncode, (0, 1), p.stderr[-2000:])
        self.assertTrue((self.tmp / "ev" / "junit.xml").exists())


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAS_HF, "needs the [hf] extra")
class TestSharedForwardPass(unittest.TestCase):
    def test_shared_pass_equals_separate_passes(self):
        from testbench.model import HFModel, ModelConfig

        model = make_tiny_model(Path(tempfile.mkdtemp()) / "tiny")
        m = HFModel(ModelConfig(str(model), batch_size=4))
        reqs = [("Question: what is two plus two?\nAnswer:", c) for c in (" A", " B", " four", " five")]
        reqs += [("the quick brown", " fox jumps"), ("", " the")]
        shared = m.loglikelihood(reqs)
        separate = [m.loglikelihood([r])[0] for r in reqs]
        for (a, ga), (b, gb) in zip(shared, separate):
            self.assertAlmostEqual(a, b, places=4)
            self.assertEqual(ga, gb)
