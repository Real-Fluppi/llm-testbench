# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately via GitHub: **Security → Report a vulnerability** on this repository.
Do not open a public issue for security problems.

## Scope and design notes

- `--allow-code` executes model-generated programs. The process-level sandbox (`src/testbench/sandbox.py`) is
  defence in depth only; the supported setup is the container launched by `bin/testbench`
  (no network, read-only root filesystem, no capabilities, no HF token).
- Model weights are loaded from safetensors only unless `--allow-pickle` is given; Hub model code runs only with
  `--trust-remote-code`.
- Dependencies are pinned in `constraints.txt` and audited against the PyPI and Debian vulnerability data on every
  build and weekly (`scripts/audit.py`).
