.PHONY: install test lint typecheck app

install:
	pip install -e ".[dev,app,vision,tracking]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy src

app:
	streamlit run app/main.py
