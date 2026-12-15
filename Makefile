.DEFAULT_GOAL := help

.PHONY: help setup format lint types test check clean download-models setup-runtime validate-prompts validate-prompts-v2 generate-prompts-v2 dry-run-arena record

help:
	@echo "Available commands:"
	@echo "  make setup   Install the project and development dependencies"
	@echo "  make format  Format the source and tests"
	@echo "  make lint    Run Ruff checks"
	@echo "  make types   Run type checks"
	@echo "  make test    Run tests"
	@echo "  make check   Run lint, type checks, and tests"
	@echo "  make clean   Remove generated caches and build artifacts"
	@echo "  make download-models MODEL_ROOT=/path  Download all supported checkpoints"
	@echo "  make setup-runtime ENGINE=voxcpm       Install one isolated engine runtime"
	@echo "  make validate-prompts                  Validate the arena-v1 prompt bank"
	@echo "  make validate-prompts-v2               Validate the arena-v2 prompt bank"
	@echo "  make generate-prompts-v2               Regenerate the arena-v2 bank with Claude (needs credentials)"
	@echo "  make dry-run-arena                     Plan all arena-v1 artifacts"
	@echo "  make record                            Record yourself reading the arena-v2 prompts"

setup:
	uv sync

download-models:
	uv run python scripts/download_models.py --model-root "$(MODEL_ROOT)" $(if $(MODEL),--model "$(MODEL)",)

setup-runtime:
	uv run python scripts/setup_runtime.py "$(ENGINE)" $(if $(RUNTIME_ROOT),--runtime-root "$(RUNTIME_ROOT)",)

validate-prompts:
	uv run tts-validate-prompts data/turkish_arena_v1.jsonl

validate-prompts-v2:
	uv run tts-validate-prompts data/turkish_arena_v2.jsonl

generate-prompts-v2:
	uv run scripts/generate_arena_v2.py --out data/turkish_arena_v2.jsonl

record:
	uv run tts-record $(if $(SPEAKER),--speaker "$(SPEAKER)",)

dry-run-arena:
	uv run tts-generate --config configs/arena-v1.yaml --dry-run

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

types:
	uv run ty check

test:
	uv run pytest

check: lint types test

clean:
	uv run python -c "import shutil; from pathlib import Path; [shutil.rmtree(p, ignore_errors=True) for name in ('__pycache__', '.pytest_cache', '.ruff_cache', 'build', 'dist') for p in Path('.').rglob(name)]"
