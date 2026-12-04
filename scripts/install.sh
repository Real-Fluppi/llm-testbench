#!/usr/bin/env bash
# Native install into ./.venv (no containers). Needed for the Apple Silicon GPU (MPS),
# since containers on macOS cannot use it. Requires Python 3.11+.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), "need Python >= 3.11"'
"$PY" -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip
case "$(uname -s)" in
  Darwin) python -m pip install -c constraints.txt torch ;;                                    # includes MPS support
  Linux)  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
            python -m pip install -c constraints.txt torch                  # CUDA build from PyPI
          else
            python -m pip install -c constraints.txt --index-url https://download.pytorch.org/whl/cpu torch
          fi ;;
  *) python -m pip install -c constraints.txt torch ;;
esac
python -m pip install -q -c constraints.txt -e ".[hf,peft]"
testbench doctor
echo
echo "installed. use: bin/testbench bench <hf-model-id>   (or: . .venv/bin/activate && testbench ...)"
