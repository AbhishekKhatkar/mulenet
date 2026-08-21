.PHONY: install data run run-fast api dash sweep report figures test clean all

PY ?= python3

install:
	$(PY) -m pip install -r requirements.txt
	cd dashboard && npm install

data:
	$(PY) scripts/make_data.py

run:
	$(PY) scripts/run_pipeline.py

run-fast:
	$(PY) scripts/run_pipeline.py --skip-baselines --rounds 15

figures:
	$(PY) scripts/make_figures.py

report:
	$(PY) scripts/make_report_html.py

test:
	$(PY) -m pytest tests/ -q

sweep:
	$(PY) scripts/dp_sweep.py

api:
	uvicorn api.main:app --reload --port 8000

dash:
	cd dashboard && npm run dev

all: data run figures report

clean:
	rm -rf data/raw/*.csv data/processed/*.parquet artifacts/*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
