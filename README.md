# DETR Object Detection Demo

Local-first DETR fine-tuning demo for `facebook/detr-resnet-50` on the Hugging Face `rishitdagli/cppe-5` PPE detection dataset. The project is built to be runnable on a CUDA Linux workstation.

## What the project does

- fine-tunes pretrained DETR on CPPE-5
- logs GPU / CUDA environment info at startup
- uses mixed precision on CUDA by default
- writes best and final checkpoints under `outputs/runs/<run>/checkpoints/`
- saves training history, validation metrics, per-image summaries, failure-analysis artifacts, and a cached 10-image example manifest
- serves a multi-tab Streamlit app for overview, gallery exploration, uploads, failure analysis, curves, and DETR concepts

## App Preview

Ground truth versus prediction from the cached example gallery:

![Ground Truth vs Prediction](docs/screenshots/07-comparison.png)

Tab screenshots for the Streamlit app are saved under `docs/screenshots/`.

## DETR Architecture

DETR is an encoder-decoder transformer detector. A CNN backbone produces image features, the transformer encoder contextualizes them, and a fixed bank of learned object queries passes through the decoder to predict a set of detections. During training, Hungarian matching aligns those query outputs with ground-truth boxes one-to-one, which is why DETR behaves like set prediction instead of anchor assignment plus NMS-heavy cleanup.

## Why CPPE-5

CPPE-5 is small enough for a local fine-tuning demo and visually easy to inspect. The classes are:

- `Coverall`
- `Face_Shield`
- `Gloves`
- `Goggles`
- `Mask`

## Repository layout

```text
app/            Streamlit UI
configs/        YAML config
data/           Hugging Face cache and local artifacts
notebooks/      Optional exploration notebook
outputs/        Runs, checkpoints, metrics, examples, visualizations
scripts/        Train / evaluate / example prep entry points
src/            Reusable training, evaluation, inference, plotting code
tests/          Lightweight unit tests
```

## Environment model

This project is intended to run in its own conda environment named `detr-demo`.

Important:
- the `Makefile` now runs commands through `conda run -n detr-demo ...`
- `make train`, `make test`, `make app`, and the other targets do not use whatever random `python` is active in your shell
- direct `python ...` commands still require `conda activate detr-demo` first
- `.vscode/settings.json` points the workspace interpreter at the same env

To confirm which interpreter the project is using:

```bash
make python-info
```

## Key assumptions

- Python 3.11+ is available locally.
- PyTorch with CUDA 12.8 support is installed or will be installed in the `detr-demo` env.
- Hugging Face dataset/model downloads can access the network.
- W&B credentials are optional. If `wandb` initialization fails, training continues locally.

## Quickstart

### 1. Create the conda environment

```bash
make env-create
```

If the env already exists and you want to resync it from `environment.yml`:

```bash
make env-update
```

If you want to work with direct Python commands instead of `make`, activate it manually:

```bash
conda activate detr-demo
```

### 2. Install pip requirements into that env

```bash
make install
```

This installs [requirements.txt] (requirements.txt) into the `detr-demo` env, not into base.

### 3. Verify interpreter and GPU visibility

```bash
make python-info
make gpu-info
```

### 4. Optional W&B credentials

```bash
export WANDB_API_KEY=...
export WANDB_ENTITY=...
export WANDB_PROJECT=detr-demo
```

### 5. Train

```bash
make train
```

Direct command:

```bash
conda activate detr-demo
python scripts/train.py --config configs/default.yaml
```

### 6. Evaluate the best checkpoint

```bash
make evaluate
```

Direct command:

```bash
conda activate detr-demo
python scripts/evaluate.py --config configs/default.yaml --checkpoint outputs/runs/<run>/checkpoints/best
```

### 7. Refresh the cached 10-image gallery

```bash
make examples
```

Direct command:

```bash
conda activate detr-demo
python scripts/prepare_examples.py \
  --config configs/default.yaml \
  --checkpoint outputs/runs/<run>/checkpoints/best \
  --per-image-results outputs/runs/<run>/evaluation/validation_per_image.jsonl
```

### 8. Launch Streamlit

```bash
make app
```

Direct command:

```bash
conda activate detr-demo
streamlit run app/streamlit_app.py
```

## Output structure

After training, a run directory looks like:

```text
outputs/runs/<timestamp>/
  config_resolved.yaml
  system_info.json
  dataset_summary.json
  label_mapping.json
  training_history.json
  checkpoints/
    best/
    final/
  evaluation/
    metrics.json
    per_image_results.json
    validation_metrics.json
    validation_per_image.jsonl
    validation_per_image.csv
    validation_failure_analysis.json
    visualizations/
  examples/
    manifest.json
    thumbs/
    images/
```

## Architecture summary

- `src/config.py` handles YAML loading plus CLI overrides.
- `src/dataset.py` downloads CPPE-5, documents the schema, and converts annotations into DETR-ready targets through the image processor.
- `src/model.py` loads pretrained DETR with dataset-specific label mappings.
- `src/trainer.py` runs the optimization loop, mixed precision, checkpointing, W&B logging, and per-epoch validation.
- `src/evaluator.py` computes loss, precision/recall/F1, optional mAP, per-image summaries, and failure buckets.
- `src/gallery.py` deterministically selects and caches 10 representative validation examples for the app.
- `app/streamlit_app.py` visualizes the run artifacts and offers live inference on uploads.

## Testing

```bash
make test
```

The tests cover:

- config loading and overrides
- DETR-style dataset sample preparation
- one-image inference output formatting
- visualization output creation

## Troubleshooting

### Packages installed into the wrong place

- run `make python-info`
- if the path is not inside the `detr-demo` env, do not use direct `python ...` commands until you `conda activate detr-demo`
- `make ...` targets already force the named conda env

### CUDA is unavailable

- confirm the installed PyTorch build inside `detr-demo` is CUDA-enabled
- confirm the NVIDIA driver is visible on the host
- re-run `make gpu-info`

### W&B login prompts or fails

- export `WANDB_API_KEY`, or
- set `wandb.enabled: false` / `wandb.mode: offline` in config overrides

### The app shows no examples

- finish a training or evaluation run first
- confirm `outputs/runs/<run>/examples/manifest.json` exists

### Hugging Face downloads fail

- check network access
- clear or change `data.cache_dir`

## Future extensions

- COCO subset experiments
- Deformable DETR comparison
- deeper confusion analysis
- attention introspection
- ONNX / TensorRT export
