.PHONY: setup lint format test smoke demo clean

UV ?= uv

setup:
	$(UV) sync --all-extras

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

test: lint
	$(UV) run pytest

smoke:
	$(UV) run injection-lab matrix --model reference --defenses none,all --adapters native --out results/smoke

demo:
	$(UV) run injection-lab matrix --model reference --adapters available --workers 16 --out results/reference

clean:
	rm -rf results/smoke .pytest_cache .ruff_cache .mypy_cache
