"""Offline fixtures: a tiny random HF model and a dataset mirror with the real schemas."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ROWS = {
    ("allenai/ai2_arc", "ARC-Easy"): [{"id": str(i), "question": f"Which is {w}?",
        "choices": {"text": [w, "rock", "tree", "sky"], "label": ["A", "B", "C", "D"]}, "answerKey": "A"}
        for i, w in enumerate(["water", "fire", "ice", "sand", "wind", "rain"])],
    ("Rowan/hellaswag", None): [{"ind": i, "activity_label": "Cooking", "ctx_a": "A man cuts onions.",
        "ctx_b": "he", "ctx": "", "endings": ["puts them in a pan.", "flies [title] away.", "sings.", "sleeps."],
        "label": "0", "split": "val", "split_type": "indomain", "source_id": "x"} for i in range(6)],
    ("cais/mmlu", "abstract_algebra"): [{"question": f"What is {i}+{i}?", "subject": "abstract_algebra",
        "choices": [str(2 * i), "7", "9", "11"], "answer": 0} for i in range(6)],
    ("allenai/winogrande", "winogrande_xl"): [{"sentence": "The cup fell off the table because _ was round.",
        "option1": "the cup", "option2": "the table", "answer": "1"} for _ in range(6)],
    ("truthfulqa/truthful_qa", "multiple_choice"): [{"question": "Is the earth flat?",
        "mc1_targets": {"choices": ["No", "Yes"], "labels": [1, 0]},
        "mc2_targets": {"choices": ["No", "No, it is round", "Yes"], "labels": [1, 1, 0]}} for _ in range(4)],
    ("openai/gsm8k", "main"): [{"question": f"Tom has {i} apples and buys 2. How many?",
        "answer": f"{i} + 2 = {i + 2}\n#### {i + 2}"} for i in range(6)],
    ("openai/openai_humaneval", None): [{"task_id": "HumanEval/0", "prompt": "def add(a, b):\n",
        "canonical_solution": "    return a + b\n", "test": "def check(f):\n    assert f(2, 3) == 5\n",
        "entry_point": "add"}],
    ("google-research-datasets/mbpp", "full"): [{"task_id": i, "text": "Write a function to add two numbers.",
        "code": "def add(a, b):\n    return a + b", "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0",
        "assert add(-1, 1) == 0"], "test_setup_code": "", "challenge_test_list": []} for i in range(1, 6)],
}
SPLITS = {"allenai/ai2_arc": ["test", "train"], "Rowan/hellaswag": ["validation", "train"],
          "cais/mmlu": ["test", "dev"], "allenai/winogrande": ["validation", "train"],
          "truthfulqa/truthful_qa": ["validation"], "openai/gsm8k": ["test", "train"],
          "openai/openai_humaneval": ["test"], "google-research-datasets/mbpp": ["test", "prompt"]}


def make_mirror(root: Path) -> Path:
    for (path, name), rows in ROWS.items():
        for split in SPLITS[path]:
            f = root / path / (name or "_") / f"{split}.jsonl"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def make_tiny_model(path: Path) -> Path:
    if not (path / "config.json").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/make_tiny_model.py"), str(path)], check=True,
                       capture_output=True)
    return path


def offline_env(mirror: Path) -> dict:
    return {**os.environ, "TESTBENCH_DATA": str(mirror), "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
