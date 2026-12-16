.PHONY: setup test train-demo experiments demo clean

PYTHON := .venv/bin/python
ifeq ($(OS),Windows_NT)
	PYTHON := .venv/Scripts/python.exe
endif

setup:
	uv venv .venv --python 3.12
	uv pip install --python $(PYTHON) -r requirements.txt
	cd frontend && npm install
	$(PYTHON) -m ml.data.prepare_tusimple --synthetic --samples --num-clips 24
	$(PYTHON) -m ml.eval.experiments --mode synthetic_demo --epochs 10 --batch-size 4 --seeds 0 1 2

test:
	$(PYTHON) -m pytest ml/tests -v

train-demo:
	$(PYTHON) -m ml.data.prepare_tusimple --synthetic --samples --num-clips 24
	$(PYTHON) -m ml.eval.experiments --mode synthetic_demo --epochs 10 --batch-size 4 --seeds 0 1 2

experiments:
	$(PYTHON) -m ml.eval.experiments --mode tusimple_full --data-dir data/tusimple --epochs 10 --seeds 0 1 2

demo:
	$(PYTHON) scripts/run_demo.py

clean:
	rm -rf runs/ data/uploads/ frontend/dist/

