# Container helpers. Everything also works without make: see README.
RT ?= $(shell command -v docker >/dev/null && echo docker || echo podman)
CUDA_INDEX ?= https://download.pytorch.org/whl/cu128
BUILD = $(RT) build $(if $(CA),--secret id=ca,src=$(CA))

.PHONY: install image image-cuda test test-core test-container audit lock bump-base
install:          ## native install into .venv (needed for the Apple Silicon GPU)
	scripts/install.sh
image:            ## CPU runtime image (amd64 + arm64)
	$(BUILD) --target runtime -t testbench:cpu .
image-cuda:       ## NVIDIA runtime image (amd64)
	$(BUILD) --target runtime -t testbench:cuda --build-arg TORCH_INDEX=$(CUDA_INDEX) .
test-core:        ## fast tests, stdlib only, no torch needed
	cd tests && PYTHONPATH=../src python3 -m unittest test_core
test:             ## all tests incl. offline end-to-end with a tiny model (needs .venv)
	cd tests && ../.venv/bin/python -m unittest test_core test_e2e
test-container:   ## all tests inside the test image, network disabled
	$(BUILD) --target test -t testbench:test . && $(RT) run --rm --network none testbench:test
audit: image      ## CVE audit of the runtime image (Python packages + Debian packages)
	$(RT) run --rm -v "$(CURDIR)/scripts/audit.py:/audit.py:ro" --entrypoint python testbench:cpu /audit.py -v
lock:             ## re-resolve dependencies and rewrite constraints.txt (then run `make audit`)
	: > constraints.txt
	$(BUILD) --target build -t testbench:build .
	$(RT) run --rm -i --entrypoint /opt/venv/bin/python testbench:build -I /dev/stdin < scripts/freeze.py > constraints.txt
bump-base:        ## pin the newest python:3.12-slim digest (picks up OS security fixes)
	@d=$$($(RT) pull -q python:3.12-slim >/dev/null && $(RT) image inspect python:3.12-slim --format '{{index .RepoDigests 0}}'); \
	 sed -i.bak "s|^ARG BASE=.*|ARG BASE=$$d|" Dockerfile && rm -f Dockerfile.bak && grep '^ARG BASE' Dockerfile
