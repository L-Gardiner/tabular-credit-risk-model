.PHONY: install lint format typecheck test check train run-api run-app clean

install:        ## Sync env from lockfile
	uv sync

lint:           ## Ruff lint
	uv run ruff check .

format:         ## Ruff format
	uv run ruff format .

typecheck:      ## Pyright
	uv run pyright

test:           ## Pytest + coverage
	uv run pytest

check: lint typecheck test  ## Full local quality gate

train:          ## Train pipeline -> models/ + docs/metrics.json + docs/img/
	uv run python -m credit_risk.train

run-api:        ## Serve FastAPI locally (http://127.0.0.1:8000 redirects to /docs)
	uv run uvicorn credit_risk.api:app --reload

run-app:        ## Serve Streamlit locally
	uv run streamlit run src/credit_risk/app.py

clean:
	rm -rf .pytest_cache .ruff_cache .pyright .coverage htmlcov
