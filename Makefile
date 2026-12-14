.PHONY: help start stop restart status logs health reindex ui node-pinned setup format lint test test-cov docker-running smoke clean

# Default target
help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

# Service management
start: ## Start all services
	docker compose up --build -d

stop: ## Stop all services
	docker compose down

restart: ## Restart all services
	docker compose restart

status: ## Show service status
	docker compose ps

logs: ## Show service logs
	docker compose logs -f

# Health checks
health: ## Check all services health
	@echo "Checking service health..."
	@set -a; . ./.env; set +a; \
	(curl -fsS http://localhost:8000/api/v1/health || echo '"API not responding"') | jq .; \
	(curl -fsS --cacert secrets/opensearch/ca.crt --user "rag_app:$$OPENSEARCH_APP_PASSWORD" https://localhost:9200/_cluster/health || echo '"OpenSearch not responding"') | jq .; \
	(curl -fsS http://localhost:8080/api/v2/monitor/health || echo '"Airflow not responding"') | jq .; \
	(curl -fsS http://127.0.0.1:3001/api/public/health || echo '"Langfuse not responding"') | jq .; \
	(curl -fsS http://localhost:11434/api/version || echo '"Ollama not responding"') | jq .

# Index
reindex: ## Rebuild the Index from every Paper the curator holds, in the API container. Needs the stack running
	docker compose exec -T api python -m src.reindex

# Interface
ui: node-pinned frontend/node_modules ## Start the interface on http://127.0.0.1:3000, which reaches the API at API_BASE_URL. Needs Node 26 and pnpm 11
	pnpm --dir frontend dev

# Installed when missing, and again when the interface's dependencies change.
frontend/node_modules: frontend/package.json frontend/pnpm-lock.yaml
	pnpm --dir frontend install --frozen-lockfile
	@touch $@

node-pinned:
	@[ "$$(node --version 2>/dev/null | cut -d. -f1)" = "v$$(cat frontend/.nvmrc)" ] || { echo "The interface needs Node $$(cat frontend/.nvmrc), as frontend/.nvmrc pins it. Switch to it with: nvm use $$(cat frontend/.nvmrc)" >&2; exit 1; }

# Development
# The interface's dependencies too, which the pre-commit hook's ESLint and Prettier need.
setup: frontend/node_modules ## Install dependencies, enable git hooks and generate missing secrets
	uv sync
	git config core.hooksPath .githooks
	scripts/generate-secrets.sh

format: ## Format code
	uv run ruff format

lint: ## Lint and type check
	uv run ruff check --fix
	uv run mypy src/

# testcontainers ignores Docker contexts, so the tests are pointed at the current one, such as Colima's.
test test-cov: export DOCKER_HOST ?= $(shell docker context inspect --format '{{.Endpoints.docker.Host}}')

test: docker-running ## Run tests against a disposable PostgreSQL, OpenSearch and Redis. Needs Docker running, not the stack
	uv run pytest

test-cov: docker-running ## Run tests with coverage
	uv run pytest --cov=src --cov-report=html

docker-running:
	@docker info > /dev/null 2>&1 || { echo "The tests need Docker running, for a disposable PostgreSQL, OpenSearch and Redis. Start it with: colima start" >&2; exit 1; }

smoke: ## Check a running stack, including every security Deviation
	uv run pytest tests/stack

# Cleanup
clean: ## Remove this project's containers and volumes
	docker compose down -v
