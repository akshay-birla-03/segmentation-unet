.PHONY: install lint fmt test run clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

fmt:
	ruff check --fix src tests

test:
	python -m pytest -q

run:
	segunet --epochs 12 --overlay overlay.png

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ *.pt *.png *.npy *.pgm
