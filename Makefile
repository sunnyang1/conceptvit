.PHONY: install test serve clean lint format

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

install:
	pip install -e ".[wandb]"

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------

test:
	python -m pytest tests/ -v

# ---------------------------------------------------------------------------
# Inference Service
# ---------------------------------------------------------------------------

serve:
	conceptvit serve start --config configs/deploy/edge.yaml

# ---------------------------------------------------------------------------
# Code Quality
# ---------------------------------------------------------------------------

lint:
	ruff check conceptvit/ tests/
	mypy conceptvit/

format:
	black conceptvit/ tests/
	ruff format conceptvit/ tests/

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache
