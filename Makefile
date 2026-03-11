CONDA_ENV ?= detr-demo
CONDA_RUN ?= conda run -n $(CONDA_ENV)
PYTHON ?= $(CONDA_RUN) python
PIP ?= $(PYTHON) -m pip
STREAMLIT ?= $(CONDA_RUN) streamlit
PYTEST ?= $(CONDA_RUN) pytest
CONFIG ?= configs/default.yaml
RUN_DIR ?= $(shell cat outputs/runs/latest_run.txt 2>/dev/null)
CHECKPOINT ?= $(RUN_DIR)/checkpoints/best
PER_IMAGE ?= $(RUN_DIR)/evaluation/validation_per_image.jsonl

.PHONY: env-create env-update install python-info gpu-info train evaluate examples infer-examples app test

env-create:
	conda env create -f environment.yml

env-update:
	conda env update -f environment.yml --prune

install:
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

python-info:
	$(PYTHON) -c "import sys; print(sys.executable)"

gpu-info:
	$(PYTHON) -c "import torch; print({'torch': torch.__version__, 'cuda': torch.cuda.is_available(), 'cuda_version': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})"

train:
	$(PYTHON) scripts/train.py --config $(CONFIG)

evaluate:
	$(PYTHON) scripts/evaluate.py --config $(CONFIG) --checkpoint $(CHECKPOINT)

examples:
	$(PYTHON) scripts/prepare_examples.py --config $(CONFIG) --checkpoint $(CHECKPOINT) --per-image-results $(PER_IMAGE)

infer-examples:
	$(PYTHON) scripts/infer_examples.py --config $(CONFIG) --checkpoint $(CHECKPOINT)

app:
	$(STREAMLIT) run app/streamlit_app.py

test:
	$(PYTEST) -q
