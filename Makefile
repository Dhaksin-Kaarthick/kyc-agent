.PHONY: setup setup-ml lint test eval eval-ml go-no-go reproduce reproduce-ml

setup:
	uv sync --locked

setup-ml:
	uv sync --locked --group ml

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

eval-ml:
	uv run --group ml python eval/scripts/run_matching.py --config matching_embeddings.yaml
	uv run --group ml python eval/scripts/make_tables.py --config matching_embeddings.yaml
	uv run --group ml python eval/scripts/compare_fpr.py

# Downloads about 5.7 GB into data/ the first time. Needs Windows and an NVIDIA GPU with 6 GB.
go-no-go:
	uv run python eval/scripts/fetch_llm.py
	uv run python eval/scripts/import_news.py
	uv run python eval/scripts/build_cases.py
	uv run python eval/scripts/make_rewrites.py --split dev
	uv run python eval/scripts/make_rewrites.py --split check
	uv run python eval/scripts/run_go_no_go.py --split check
	uv run python eval/scripts/run_go_no_go.py --split check --model granite
	uv run python eval/scripts/explore_order.py

reproduce-ml:
	uv run python eval/scripts/build_dataset.py
	uv run --group ml python eval/scripts/select_embedding.py
	uv run --group ml python eval/scripts/train_embedding.py
	$(MAKE) eval-ml
	$(MAKE) go-no-go
