# syntax=docker/dockerfile:1
# Only base: the official python image. GPU support comes from the CUDA build of the torch wheel,
# so no vendor (NVIDIA/vLLM/...) images are involved.
#   CPU  (amd64/arm64): docker build -t testbench:cpu .
#   CUDA (amd64):       docker build -t testbench:cuda --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 .
# Behind a TLS-intercepting proxy: add --secret id=ca,src=/path/to/ca.crt
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface HOME=/tmp TESTBENCH_OUT=/app/reports/bench

WORKDIR /app
COPY pyproject.toml ./
# heavy dependencies first, in their own layer: code changes don't reinstall torch
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install --index-url "$TORCH_INDEX" torch \
 && python -c "import tomllib; e = tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']; print('\\n'.join(e['hf'] + e['peft'] + e['multigpu']))" \
    | xargs -d '\n' pip install \
 && python -c "import torch, transformers, datasets; print('torch', torch.__version__)"
COPY src ./src
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install --no-deps .
COPY scripts ./scripts
COPY suites ./suites
COPY tests ./tests
RUN useradd -m -u 10001 testbench && mkdir -p /cache/huggingface /app/reports \
 && chown -R testbench /cache /app/reports
USER testbench
ENTRYPOINT ["testbench"]
CMD ["doctor"]
