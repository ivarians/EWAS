.PHONY: test lint fix install dev-install clean

test:
	pytest tests/ -v --tb=short

lint:
	ruff check .

fix:
	ruff check . --fix

install:
	pip install -r requirements.txt

dev-install:
	pip install -r requirements.txt -r requirements-dev.txt

clean:
	ruff clean
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
