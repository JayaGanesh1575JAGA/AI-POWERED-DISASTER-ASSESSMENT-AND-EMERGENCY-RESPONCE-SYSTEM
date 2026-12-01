PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup data test eval app clean

setup:
	$(PYTHON) -m pip install -r requirements-local.txt

data:
	$(PYTHON) -m ingest.sample_data

test:
	$(PYTHON) -m pytest -q tests

eval: data
	$(PYTHON) -m pytest -q tests
	$(PYTHON) -m eval.run_eval

app:
	.venv/bin/streamlit run streamlit_app.py

web:
	.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache data/cache outputs
