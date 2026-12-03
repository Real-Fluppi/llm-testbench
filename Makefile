# Container helpers. Everything also works without make: see README.
RT ?= $(shell command -v docker >/dev/null && echo docker || echo podman)
CUDA_INDEX ?= https://download.pytorch.org/whl/cu128

.PHONY: install image image-cuda test test-core test-container
install:          ## native install into .venv (needed for Apple Silicon GPU)
	scripts/install.sh
image:            ## CPU image (amd64 + arm64)
	$(RT) build -t testbench:cpu .
image-cuda:       ## NVIDIA image (amd64)
	$(RT) build -t testbench:cuda --build-arg TORCH_INDEX=$(CUDA_INDEX) .
test-core:        ## fast tests, stdlib only, no torch needed
	cd tests && PYTHONPATH=../src python3 -m unittest test_core
test:             ## all tests incl. offline end-to-end with a tiny model (needs .venv)
	cd tests && ../.venv/bin/python -m unittest test_core test_e2e
test-container: image  ## all tests inside the image, network disabled
	$(RT) run --rm --network none -w /app/tests --entrypoint python testbench:cpu -m unittest test_core test_e2e
