.DEFAULT_GOAL := help
.PHONY: help dev check test scenes

help: ## List targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

dev: ## Run API + poller and the web app (free ports, Ctrl+C stops both)
	@scripts/dev.sh

check: ## Lint, types and tests for the library, server and web app
	uvx ruff@0.16.1 check src tests scripts
	uvx ruff@0.16.1 format --check src tests scripts
	uvx ty@0.0.65 check src --python .venv
	uv run pytest
	cd server && uv run pytest
	cd web && pnpm check && pnpm test

test: ## Fast offline tests only
	uv run pytest

scenes: ## Regenerate web/public/scenes from the scene modules
	uv run python scripts/export_scenes.py
