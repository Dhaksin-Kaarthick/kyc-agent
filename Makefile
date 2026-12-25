.PHONY: setup lint test eval reproduce

setup:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src eval/scripts

test:
	uv run pytest -m "not data" --cov=kyc

eval:
	uv run python eval/scripts/run_matching.py

reproduce:
	uv run python eval/scripts/build_dataset.py
	uv run python eval/scripts/run_matching.py
	uv run python eval/scripts/make_tables.py
