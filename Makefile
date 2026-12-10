# Developer shortcuts. Using the tool itself never requires make.
VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: help install lint fmt type test test-all schema docs check clean \
        image image-check image-arm64 fixtures

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "%-12s %s\n", $$1, $$2}'

install: ## Install the package and dev extras into .venv
	uv pip install --python $(PY) -e ".[chem,vina,dev]"

lint: ## ruff check + format check
	$(VENV)/bin/ruff check src tests scripts
	$(VENV)/bin/ruff format --check src tests scripts

fmt: ## Apply ruff formatting and autofixes
	$(VENV)/bin/ruff check --fix src tests scripts
	$(VENV)/bin/ruff format src tests scripts

type: ## mypy
	$(VENV)/bin/mypy

test: ## Fast tests (no real docking)
	$(PY) -m pytest -m "not vina" -p no:warnings

test-all: ## Every test, including real docking
	$(PY) -m pytest -p no:warnings

schema: ## Regenerate the committed schema and docs artifacts
	$(PY) scripts/generate_docs.py

docs: schema ## Alias for schema

check: lint test ## What CI runs on a pull request

image: ## Build the container image for this architecture
	docker build -f docker/Dockerfile -t spolia:dev .

image-check: image ## Build, then verify the image end to end
	docker run --rm spolia:dev doctor --json | jq -e '.result.ok'
	docker run --rm spolia:dev schema --json | jq -e '.result.commands | length > 0'
	./scripts/image_smoke.sh spolia:dev

image-arm64: ## Build the arm64 image. Needs binfmt/QEMU registered on the host.
	docker buildx build --platform linux/arm64 -f docker/Dockerfile -t spolia:arm64 .

fixtures: ## Re-record fixtures/cache/poses.sqlite (needs [chem,vina])
	SPOLIA=$(VENV)/bin/spolia ./scripts/record_poses.sh

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
