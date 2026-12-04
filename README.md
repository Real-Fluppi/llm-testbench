# llm-testbench

Benchmark and test Hugging Face LLMs on any machine: Linux/macOS/Windows (WSL), CPU, NVIDIA GPU, Apple Silicon.
Self-contained: the benchmark runner, task implementations, scoring, code sandbox and reports are this repo's own code.
Dependencies are only the Hugging Face loading stack (`transformers`, `datasets`, `huggingface_hub`, `torch`);
the only container base is the official `python:3.12-slim` image.

## Start

| Machine | Setup | Run |
|---|---|---|
| Any Linux/macOS with Docker or Podman | nothing | `bin/testbench bench Qwen/Qwen2.5-0.5B-Instruct` |
| Linux + NVIDIA GPU | NVIDIA container toolkit | same command; GPU image picked automatically |
| Mac (Apple Silicon GPU) | `scripts/install.sh` (containers on macOS can't use the GPU) | same command; uses `.venv` |
| Kubernetes | build + push image | `k8s/sweep-job.yaml` (indexed Job, spot-safe) |

`bin/testbench` builds the image on first use, mounts your HF cache (`~/.cache/huggingface`) and `./reports`,
and passes `HF_TOKEN` through (only needed for gated models such as Llama).

```bash
bin/testbench doctor                                   # what was detected (device, cache, token)
bin/testbench presets                                  # presets and tasks
bin/testbench bench mistralai/Mistral-7B-Instruct-v0.3 --preset standard
bin/testbench bench Qwen/Qwen2.5-1.5B --tasks mmlu,gsm8k --revision <commit>   # pin for reproducibility
bin/testbench bench org/base-model --peft org/lora-adapter
bin/testbench sweep plans/example.toml                 # many models x presets in one go
bin/testbench report                                   # leaderboard of everything in reports/bench
```

## Cost efficiency

Compute time is the cost driver, so the defaults minimise it:

| Lever | Effect |
|---|---|
| Shared forward passes | answers that need the same prompt pass are scored together: MMLU (4 single-token answers) needs 4x fewer passes, measured 800 requests -> 200 passes |
| Request cache (SQLite) | every scored request is checkpointed: interrupted runs resume, re-runs are free. Makes **spot/preemptible GPUs** (typically 60-90% cheaper) safe to use |
| Result skipping | finished model x task results are skipped before any download or model load (`--force` to redo) |
| Adaptive batching | GPU/MPS start at batch 32 and halve on out-of-memory instead of crashing |
| CPU quota aware | torch threads follow the container's CPU limit (no oversubscription under Docker/Kubernetes) |
| Lean images | CPU-only torch wheel, no pip/build tools in the runtime image, torch in a cached layer (code changes rebuild in seconds) |
| Downloads | safetensors only, no duplicate weight formats; one shared HF cache volume |
| `quick` preset / `--limit` | cheap smoke tests before paying for full runs |
| CI | skips docs-only changes, cancels superseded runs, 30-minute cap |

Rule of thumb: run `quick` on CPU first; run `standard` on a single spot GPU (a 7B model fits a 24 GB card in bf16).

## Sweeps and orchestration

A plan file runs many models (and presets) with one command; see `plans/example.toml`.
```bash
bin/testbench sweep plans/example.toml --fetch         # download everything first (optional)
bin/testbench sweep plans/example.toml                 # run; failures of one model don't stop the rest
bin/testbench sweep plans/example.toml --shard 0/2     # split across machines: run 1/2 on another one
```
Kubernetes: `k8s/sweep-job.yaml` is an indexed Job, one shard per pod, with preemption-tolerant retries,
a 48 h cost cap, automatic cleanup and a hardened pod (non-root, read-only root filesystem, no capabilities,
seccomp, no service-account token). Storage: `k8s/storage.yaml` (HF cache + results/request cache).

## Presets and tasks

| Preset | Tasks | Notes |
|---|---|---|
| `quick` (default) | arc_easy, hellaswag, 100 examples each | sanity check, minutes on CPU |
| `standard` | arc_challenge 25-shot, hellaswag 10, mmlu 5, winogrande 5, gsm8k 5, truthfulqa_mc2 0 | Open LLM Leaderboard v1 set |
| `code` | humaneval 0-shot, mbpp 3-shot (pass@1, greedy) | executes model code: `--allow-code` |

Individual tasks: `arc_easy arc_challenge hellaswag mmlu mmlu_<subject> winogrande truthfulqa_mc2 gsm8k humaneval mbpp`, or a custom task file.

**Scoring.** Multiple choice: `acc` = argmax of log p(choice | prompt); `acc_norm` = the same, length-normalized by characters.
MMLU `acc` is the micro average over all 14k questions. TruthfulQA MC2 = normalized probability mass on true answers.
GSM8K: strict (`#### N`) and flexible (last number) exact match. Code: pass@1 with greedy decoding.
Every result carries a standard error.

**Comparability.** Prompt formats, splits, shot counts and metrics follow the EleutherAI harness conventions
behind the Open LLM Leaderboard. The few-shot *samples* are drawn with this repo's own seeded sampler, so expect
small deviations (typically below 1 point) from published numbers; relative comparisons between models run here
are exact like-for-like. `--limit` runs are marked `*` and are not comparable to full-set numbers.
For instruct models, `--chat` applies the model's chat template.

## Results

`reports/bench/<model>/<task>_<timestamp>.json`: metrics, stderr, few-shot, limit, full config, library versions,
device and runtime. `--log-samples` adds per-example prompts/predictions (`.samples.jsonl`).
`reports/bench/leaderboard.{md,csv,json}`: latest result per model x task.

## Offline and air-gapped machines

```bash
bin/testbench fetch org/model --preset standard --mirror ./mirror   # on a connected machine
# copy ~/.cache/huggingface and ./mirror to the target, then:
TESTBENCH_DATA=./mirror HF_HUB_OFFLINE=1 bin/testbench bench org/model --preset standard
```
The mirror is plain JSONL (`<dataset>/<config>/<split>.jsonl`).

## Code benchmarks (sandbox)

`--allow-code` runs model-written programs. Layers:
1. Each program runs in a separate process with CPU/memory/file-size limits and a timeout, as `nobody` if started as root,
   and with the bare interpreter (`-I`), so it sees the stdlib only.
2. `bin/testbench` adds container isolation for these runs: no network, read-only filesystem, all capabilities dropped,
   `no-new-privileges`, PID limit. Fetch first (`bin/testbench fetch org/model --preset code`), since the run is offline.
3. On Kubernetes, apply `k8s/code-sandbox-netpol.yaml` and label the pod `testbench-sandbox: "true"`.

The HF token is never passed into code-benchmark containers. Programs run in their own process group, which
is killed as a whole on timeout, so forked children can't outlive the check.

Layer 1 alone is not a security boundary; don't run `--allow-code` natively on a machine you care about.

## Custom tasks

```toml
# my_task.toml
name = "my_task"
type = "multiple_choice"            # or "generate" (exact match on `target`)
data = "my_task.jsonl"              # one JSON object per line, relative to this file
prompt = "Question: {question}\nAnswer:"
choices = "choices"
label = "label"
```
`bin/testbench bench org/model --tasks path/to/my_task.toml`

## Prompt evals (behavioural tests)

TOML suites with assertions: `contains`, `not_contains`, `equals`, `regex`, `json_valid`, `json_schema` (subset:
type/required/properties/items/enum), `max_chars`, `latency_ms_max`, `llm_judge` (`--judge-model`, default = model under test).
```bash
bin/testbench eval suites/smoke.toml Qwen/Qwen2.5-1.5B-Instruct     # exit 0 = all pass, 1 = failures; JUnit XML in reports/evals
bin/testbench eval suites/mock-selftest.toml mock                   # wiring test, no download
```

## Hardware notes

- Device is auto-detected (`cuda` > `mps` > `cpu`); override with `--device`. Multiple GPUs: the model is sharded (`accelerate`).
- `--dtype auto` uses the checkpoint dtype on GPU/MPS and float32 on CPU. Memory needed ~ params x 2 bytes (bf16) or x 4 (fp32):
  a 7B model needs ~15 GB GPU memory in bf16, ~30 GB RAM on CPU.
- CPU is fine for models up to ~1-3B with `quick`; `standard` on a 7B model wants a GPU (hours on CPU).
- Images: CPU image for amd64 and arm64 (Raspberry Pi 5, Graviton); CUDA image for amd64.

## Security and vulnerabilities

- Weights load from **safetensors only**; legacy pickle (`.bin`) weights can execute code when loaded and need
  `--allow-pickle`. Hub model code is never executed unless `--trust-remote-code`.
- Base image pinned by digest (`make bump-base` to update), Debian security updates applied at build time,
  no pip/setuptools/ensurepip in the runtime image, non-root user.
- All Python dependencies pinned in `constraints.txt` (`make lock` re-resolves).
- `make audit` / CI (every build + weekly) checks every installed Python package against the PyPI vulnerability
  data and every Debian package against the Debian security tracker, using `scripts/audit.py` (stdlib only,
  no third-party scanner). It fails on any known issue that has a fix; unfixed Debian issues are listed with `-v`.

## Development

```bash
make test-core        # stdlib only, seconds
make test             # + end-to-end with a tiny random model, fully offline (needs scripts/install.sh)
make test-container   # all tests inside the image with networking disabled
make audit            # CVE audit of the runtime image
make lock             # re-resolve and pin dependencies
```
