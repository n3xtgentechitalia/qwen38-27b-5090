# Qwen3.8-27B NVFP4 on RTX 5090 — common operations.
# `make` with no target prints the list.

COMPOSE   ?= docker compose
CONTAINER ?= qwen38
PORT      ?= 8080
ALIAS     ?= qwen3.8-27b
PYTHON    ?= python3

# .env is required by docker compose for interpolation. Targets that only lint
# fall back to .env.example so the repo is checkable on a fresh clone.
ENV_FILE := $(if $(wildcard .env),.env,.env.example)

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this list
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1;36m%-18s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- verification

.PHONY: lint
lint: ## shellcheck + yamllint + docker compose validation (no GPU)
	@echo "== shellcheck"
	@find . -name '*.sh' -not -path './.git/*' -print0 \
	  | xargs -0 shellcheck --external-sources --exclude=SC1091 --severity=warning
	@echo "== yamllint"
	@yamllint -d "{extends: relaxed, rules: {line-length: {max: 120}}}" \
	  docker-compose.yml .github/
	@echo "== docker compose config (using $(ENV_FILE))"
	@$(COMPOSE) --env-file $(ENV_FILE) config --quiet
	@echo "OK"

.PHONY: test
test: ## Unit tests: config contract, entrypoint flag assembly, compose (no GPU)
	@$(PYTHON) -m pytest tests -v -m "not integration"

.PHONY: test-integration
test-integration: ## Endpoint tests: needs the model loaded and answering
	@$(PYTHON) -m pytest tests -v -m integration

.PHONY: check
check: lint test ## lint + test, what CI runs

# ---------------------------------------------------------------- installation

.PHONY: download
download: ## Download the NVFP4 checkpoint (~20.6 GB, resumable)
	@./scripts/download-model.sh

.PHONY: pull
pull: ## Pull the vLLM image named in .env
	@$(COMPOSE) pull

# ------------------------------------------------------------------- operations

.PHONY: up
up: .env ## Start the server in the background
	@$(COMPOSE) up -d
	@echo "First start: 1m41s with a warm compile cache, 3m13s cold."
	@echo "Follow with: make logs"

.PHONY: down
down: ## Stop and remove the container
	@$(COMPOSE) down

.PHONY: restart
restart: ## Recreate the container, picking up .env changes
	@$(COMPOSE) up -d --force-recreate

.PHONY: logs
logs: ## Follow the logs
	@$(COMPOSE) logs -f

.PHONY: ps
ps: ## Container state and health
	@$(COMPOSE) ps

.PHONY: health
health: ## One-line readiness check
	@curl -fsS -m 5 http://localhost:$(PORT)/health >/dev/null \
	  && echo "ready: $$(curl -fsS http://localhost:$(PORT)/v1/models | $(PYTHON) -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" \
	  || { echo "not ready — make logs"; exit 1; }

.PHONY: vram
vram: ## Current VRAM usage
	@nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader \
	  2>/dev/null || echo "nvidia-smi not available"

# ----------------------------------------------------------------- measurement

.PHONY: smoke
smoke: ## Functional check of a running endpoint (health, models, chat, tools)
	@./scripts/smoke-test.sh http://localhost:$(PORT)

.PHONY: bench
bench: ## Concurrency benchmark against a running endpoint
	@$(PYTHON) scripts/bench.py --levels 1,4,16 --prompt-tokens 512 \
	  --max-tokens 200 --effort medium --label "make bench"


# ------------------------------------------------------------------------ misc

.env:
	@echo "No .env found. Create it with:  cp .env.example .env" >&2
	@exit 1

.PHONY: clean
clean: ## Remove test and Python caches (keeps models/ and cache/)
	@rm -rf .pytest_cache tests/__pycache__ tests/integration/__pycache__ __pycache__
	@echo "OK"
