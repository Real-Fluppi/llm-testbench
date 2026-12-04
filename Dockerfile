# syntax=docker/dockerfile:1
# Only base: the official python image, pinned by digest (bump with `make bump-base`).
# GPU support comes from the CUDA build of the torch wheel: no vendor images.
#   CPU  (amd64/arm64): docker build -t testbench:cpu .
#   CUDA (amd64):       docker build -t testbench:cuda --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 .
#   tests:              docker build --target test -t testbench:test .
# Behind a TLS-intercepting proxy add: --secret id=ca,src=/path/to/ca.crt
ARG BASE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# ---- build: resolve and install everything into a self-contained venv ----
FROM ${BASE} AS build
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv --without-pip /opt/venv
WORKDIR /src
COPY pyproject.toml constraints.txt ./
# heavy dependencies in their own layer: code changes don't reinstall torch.
# Only the torch wheel comes from the PyTorch index (--no-deps); everything else resolves from PyPI alone,
# so no package name can be satisfied from the wrong index (no dependency confusion).
# constraints.txt pins the whole tree to audited versions (refresh with `make lock`).
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install --upgrade pip \
 && TORCH=$(grep '^torch==' constraints.txt || echo torch) \
 && pip --python /opt/venv/bin/python install --no-deps --index-url "$TORCH_INDEX" "$TORCH" \
 && python -c "import tomllib; e = tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']; print('\\n'.join(e['hf'] + e['peft'] + e['multigpu']))" \
    | xargs -d '\n' pip --python /opt/venv/bin/python install -c constraints.txt "$TORCH"
COPY src ./src
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip --python /opt/venv/bin/python install --no-deps . \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} + \
 && /opt/venv/bin/python -c "import torch, transformers, datasets, testbench; print('torch', torch.__version__)"

# ---- runtime: base + OS security updates + the venv; no pip, no build tools ----
FROM ${BASE} AS runtime
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/* \
 && python -m pip uninstall -y pip setuptools wheel 2>/dev/null; \
    rm -rf /usr/local/lib/python3*/ensurepip /root/.cache \
 && useradd -m -u 10001 testbench && mkdir -p /cache/huggingface /app/reports \
 && chown -R testbench /cache /app/reports
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/cache/huggingface HOME=/tmp TESTBENCH_OUT=/app/reports/bench HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
COPY suites ./suites
COPY plans ./plans
USER testbench
ENTRYPOINT ["testbench"]
CMD ["doctor"]

# ---- test: runtime + test suite and fixtures (CI only; not shipped) ----
FROM runtime AS test
COPY scripts ./scripts
COPY tests ./tests
WORKDIR /app/tests
ENTRYPOINT ["python", "-m", "unittest"]
CMD ["test_core", "test_e2e"]
