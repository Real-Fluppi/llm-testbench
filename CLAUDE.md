# Repository rules

- Dependency policy (owner's requirement): no third-party frameworks, images or tooling. Allowed: Python stdlib and the
  Hugging Face loading stack (torch, transformers, datasets, huggingface_hub, tokenizers, safetensors, peft, accelerate).
  Container base: official `python` image only. No marketplace GitHub Actions. Ask before adding any dependency.
- Tests use stdlib `unittest`. `tests/test_core.py` must keep running without torch.
- Benchmark prompt formats/metrics follow the Open LLM Leaderboard (EleutherAI harness) conventions; changing one
  changes comparability, so note it in the README.
- Never run generated code outside `testbench.sandbox`.
- Dependencies are pinned in constraints.txt (`make lock`); every change must pass `make audit` (no fixable CVEs).
- Keep cost levers intact: request cache, result skipping, shared forward passes, adaptive batching.
- `bin/testbench` must stay bash-3.2 compatible (macOS): no empty-array expansion under `set -u`.
