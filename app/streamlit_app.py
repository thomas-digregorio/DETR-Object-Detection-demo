from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components import (
    dataframe_from_records,
    inject_theme,
    render_detection_table,
    render_detr_diagram,
    render_hero,
    render_info_cards,
    render_metric_cards,
)
from app.plotting import (
    class_distribution_figure,
    history_frame,
    image_to_png_bytes,
    render_detection_views,
    training_curves_figure,
    validation_metrics_figure,
)
from src.inference import load_predictor, predict_image
from src.utils import find_latest_run, load_json


st.set_page_config(page_title="DETR CPPE-5 Demo", layout="wide")
inject_theme()


@st.cache_data(show_spinner=False)
def list_run_directories(root: str = "outputs/runs") -> list[str]:
    root_path = Path(root)
    if not root_path.exists():
        return []
    return sorted([str(path.resolve()) for path in root_path.iterdir() if path.is_dir()], reverse=True)


@st.cache_data(show_spinner=False)
def load_yaml_file(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@st.cache_data(show_spinner=False)
def load_run_bundle(run_dir: str) -> dict[str, Any]:
    run_path = Path(run_dir)
    failure_path = run_path / "artifacts" / "failure_analysis.json"
    if not failure_path.exists():
        failure_path = run_path / "evaluation" / "validation_failure_analysis.json"
    bundle = {
        "config": load_yaml_file(str(run_path / "config_resolved.yaml")) if (run_path / "config_resolved.yaml").exists() else {},
        "system_info": load_json(run_path / "system_info.json") if (run_path / "system_info.json").exists() else {},
        "dataset_schema": load_json(run_path / "dataset_summary.json") if (run_path / "dataset_summary.json").exists() else (load_json(run_path / "dataset_schema.json") if (run_path / "dataset_schema.json").exists() else {}),
        "dataset_summary": load_json(run_path / "artifacts" / "dataset_summary.json") if (run_path / "artifacts" / "dataset_summary.json").exists() else {},
        "label_mapping": load_json(run_path / "label_mapping.json") if (run_path / "label_mapping.json").exists() else {},
        "training_history": load_json(run_path / "training_history.json") if (run_path / "training_history.json").exists() else {"epochs": []},
        "evaluation_metrics": load_json(run_path / "evaluation" / "metrics.json") if (run_path / "evaluation" / "metrics.json").exists() else {},
        "per_image_results": load_json(run_path / "evaluation" / "per_image_results.json") if (run_path / "evaluation" / "per_image_results.json").exists() else [],
        "failure_analysis": load_json(failure_path) if failure_path.exists() else {},
        "manifest": load_json(run_path / "examples" / "manifest.json") if (run_path / "examples" / "manifest.json").exists() else {"examples": []},
    }
    return bundle


@st.cache_resource(show_spinner=False)
def load_predictor_resource(run_dir: str):
    return load_predictor(run_dir, checkpoint_name="best")


def choose_run_dir() -> str | None:
    configured_default = None
    latest = find_latest_run("outputs/runs")
    run_choices = list_run_directories()
    if latest is not None and str(latest.resolve()) not in run_choices:
        run_choices.insert(0, str(latest.resolve()))
    if not run_choices:
        return None

    configured_default = run_choices[0]
    return st.sidebar.selectbox("Run directory", run_choices, index=run_choices.index(configured_default))


def selected_example_from_manifest(examples: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not examples:
        return None
    selected_id = st.session_state.get("selected_example_id", examples[0]["image_id"])
    if selected_id not in [example["image_id"] for example in examples]:
        selected_id = examples[0]["image_id"]
        st.session_state["selected_example_id"] = selected_id
    for example in examples:
        if example["image_id"] == selected_id:
            return example
    return examples[0]


def example_original_path(example: dict[str, Any]) -> str | None:
    return example.get("original_image") or example.get("visualizations", {}).get("original")


def example_thumbnail_path(example: dict[str, Any]) -> str | None:
    return example.get("thumbnail") or example_original_path(example)


def example_ground_truth_records(example: dict[str, Any]) -> list[dict[str, Any]]:
    return example.get("ground_truth_objects") or example.get("ground_truth") or []


def example_prediction_records(example: dict[str, Any]) -> list[dict[str, Any]]:
    return example.get("predicted_objects") or example.get("predictions") or []


def render_gallery_selector(examples: list[dict[str, Any]]) -> None:
    if not examples:
        st.info("No example manifest found yet. Run training or the example preparation scripts first.")
        return

    columns = st.columns(5)
    for index, example in enumerate(examples):
        column = columns[index % 5]
        image_path = example_thumbnail_path(example)
        if image_path and Path(image_path).exists():
            column.image(image_path, use_container_width=True)
        else:
            column.caption(f"Image {example['image_id']}")
        label = f"#{example['image_id']}"
        if column.button(label, key=f"example-{example['image_id']}", use_container_width=True):
            st.session_state["selected_example_id"] = example["image_id"]


def render_overview(bundle: dict[str, Any], run_dir: str) -> None:
    config = bundle["config"]
    dataset_schema = bundle["dataset_schema"]
    dataset_summary = bundle["dataset_summary"]
    evaluation_metrics = bundle["evaluation_metrics"]
    history = bundle["training_history"]
    system_info = bundle["system_info"]
    id2label = {int(key): value for key, value in bundle["label_mapping"].get("id2label", {}).items()}
    model_name = config.get("model", {}).get("name", config.get("model", {}).get("checkpoint", "N/A"))
    split_sizes = dataset_summary.get("split_sizes", {})

    render_hero(
        title="DETR Object Detection Demo",
        kicker="Local-first fine-tuning on CPPE-5",
        copy=(
            "This app explores a fine-tuned DETR detector that predicts object boxes as a set, rather than through anchors or "
            "hand-designed proposal pipelines. The goal is to make the training artifacts, validation behavior, and DETR concepts visible."
        ),
    )
    render_metric_cards(
        [
            {"label": "Checkpoint", "value": model_name, "subtitle": "Pretrained base model"},
            {"label": "Validation mAP", "value": evaluation_metrics.get("map", "N/A"), "subtitle": "Computed from the saved best checkpoint"},
            {"label": "Validation F1", "value": evaluation_metrics.get("f1", "N/A"), "subtitle": "Greedy IoU@0.50 summary"},
            {"label": "Epochs Logged", "value": len(history.get("epochs", [])), "subtitle": f"Run: {Path(run_dir).name}"},
        ]
    )

    render_info_cards(
        [
            {
                "title": "What DETR is",
                "body": "DETR treats detection as direct set prediction. A transformer decoder emits a fixed number of object slots, each with a class and box.",
            },
            {
                "title": "Object queries",
                "body": "Object queries are learned embeddings that stand in for detection slots. During decoding, each query asks the encoded image for evidence about one potential object.",
            },
            {
                "title": "Cross-attention",
                "body": "Decoder cross-attention lets each query focus on the spatial image features most relevant to its current hypothesis.",
            },
            {
                "title": "Why set prediction matters",
                "body": "Hungarian matching aligns predictions with ground truth one-to-one during training, so DETR does not need non-max suppression to clean up duplicates.",
            },
            {
                "title": "CPPE-5 classes",
                "body": ", ".join(id2label[index] for index in sorted(id2label)) if id2label else "mask, gloves, goggles, coveralls, face shield",
            },
            {
                "title": "System metadata",
                "body": f"Torch {system_info.get('torch_version', 'N/A')} | CUDA {system_info.get('cuda_version', 'N/A')} | GPU {system_info.get('gpu_name', 'N/A')}",
            },
            {
                "title": "Dataset size",
                "body": f"Train split: {split_sizes.get('train', 'N/A')} | Validation split: {split_sizes.get('validation', 'N/A')}",
            },
        ],
        columns_per_row=3,
    )

    ground_truth_counts = (
        dataset_summary.get("class_distribution", {}).get("train")
        or dataset_schema.get("split_class_counts", {}).get("train")
        or next(iter(dataset_summary.get("class_distribution", {}).values()), {})
    )
    if ground_truth_counts:
        st.plotly_chart(class_distribution_figure(ground_truth_counts, "Training split class distribution"), use_container_width=True)


def render_example_gallery(run_dir: str, bundle: dict[str, Any]) -> None:
    manifest_examples = bundle["manifest"].get("examples", [])
    id2label = {int(key): value for key, value in bundle["label_mapping"].get("id2label", {}).items()}
    if not manifest_examples:
        st.info("No cached example gallery is available for this run yet.")
        return

    controls = st.columns([1.1, 1, 1, 1])
    threshold = controls[0].slider("Confidence threshold", min_value=0.05, max_value=0.95, value=float(bundle["config"].get("app", {}).get("default_threshold", 0.35)), step=0.05)
    show_gt = controls[1].toggle("Show ground truth", value=True)
    show_predictions = controls[2].toggle("Show predictions", value=True)
    color_mode = controls[3].selectbox("Color mode", ["By class", "Uniform"])

    render_gallery_selector(manifest_examples)
    selected = selected_example_from_manifest(manifest_examples)
    if selected is None:
        return

    image_path = example_original_path(selected)
    if image_path is None or not Path(image_path).exists():
        st.error("The selected example is missing its original image asset.")
        return

    image = Image.open(image_path).convert("RGB")
    gt_records = example_ground_truth_records(selected)
    pred_records = [
        record for record in example_prediction_records(selected) if float(record.get("score", 0.0)) >= threshold
    ]

    try:
        predictor = load_predictor_resource(run_dir)
        live_prediction = predict_image(predictor, image=image, threshold=threshold)
        pred_records = live_prediction["detections"]
        latency_text = f"{live_prediction['latency_ms']} ms"
    except Exception as exc:
        cached_latency = selected.get("cached", {}).get("latency_ms")
        latency_text = f"{cached_latency} ms (cached)" if cached_latency is not None else "cached only"
        st.caption(f"Live inference unavailable, falling back to cached predictions: {exc}")

    rendered = render_detection_views(
        image=image,
        gt_records=gt_records,
        pred_records=pred_records,
        label_map=id2label,
        show_gt=show_gt,
        show_predictions=show_predictions,
        color_mode=color_mode,
    )
    st.caption(f"Image ID {selected['image_id']} | live inference latency: {latency_text}")
    image_columns = st.columns(4)
    image_columns[0].image(rendered["original"], caption="Original", use_container_width=True)
    image_columns[1].image(rendered["ground_truth"], caption="Ground truth", use_container_width=True)
    image_columns[2].image(rendered["prediction"], caption="Prediction", use_container_width=True)
    image_columns[3].image(rendered["side_by_side"], caption="Side by side", use_container_width=True)

    table_columns = st.columns(2)
    with table_columns[0]:
        render_detection_table("Ground-truth objects", gt_records, include_score=False)
    with table_columns[1]:
        render_detection_table("Predicted objects", pred_records, include_score=True)


def render_upload_tab(run_dir: str, bundle: dict[str, Any]) -> None:
    id2label = {int(key): value for key, value in bundle["label_mapping"].get("id2label", {}).items()}
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    threshold = st.slider("Upload confidence threshold", min_value=0.05, max_value=0.95, value=0.35, step=0.05, key="upload-threshold")
    if uploaded_file is None:
        st.info("Upload a PPE image to run object detection.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    try:
        predictor = load_predictor_resource(run_dir)
        prediction = predict_image(predictor, image=image, threshold=threshold)
    except Exception as exc:
        st.error(f"Could not run inference: {exc}")
        return

    rendered = render_detection_views(
        image=image,
        gt_records=[],
        pred_records=prediction["detections"],
        label_map=id2label,
        show_gt=False,
        show_predictions=True,
        color_mode="By class",
    )
    stats = st.columns(3)
    stats[0].metric("Detections", len(prediction["detections"]))
    stats[1].metric("Latency (ms)", prediction["latency_ms"])
    stats[2].metric("Threshold", threshold)

    st.image(rendered["prediction"], caption="Predictions", use_container_width=True)
    render_detection_table("Predicted objects", prediction["detections"], include_score=True)
    st.download_button(
        label="Download annotated image",
        data=image_to_png_bytes(rendered["prediction"]),
        file_name="detr_prediction.png",
        mime="image/png",
    )


def render_failure_analysis(bundle: dict[str, Any]) -> None:
    per_image_results = bundle["per_image_results"]
    failure_analysis = bundle.get("failure_analysis", {})
    if not per_image_results:
        st.info("Evaluation summaries are not available yet.")
        return

    low_confidence = failure_analysis.get("low_confidence_examples") or sorted(
        per_image_results,
        key=lambda record: (record.get("mean_confidence", 0.0), record["image_id"]),
    )[:3]
    missed = failure_analysis.get("missed_object_examples") or [record for record in per_image_results if record.get("fn", 0) > 0][:3]
    false_positive = failure_analysis.get("false_positive_examples") or [record for record in per_image_results if record.get("fp", 0) > 0][:3]

    render_info_cards(
        [
            {
                "title": "Missed small objects",
                "body": "DETR can under-detect tiny PPE items because the decoder must reason over a fixed number of coarse object queries.",
            },
            {
                "title": "Localization drift",
                "body": "Bounding boxes may cover the right object but land loosely, especially when gloves or goggles overlap with cluttered clothing.",
            },
            {
                "title": "Threshold sensitivity",
                "body": "A small threshold change can remove weak but useful detections or admit more false positives. The gallery slider lets you feel that tradeoff directly.",
            },
        ]
    )

    for section_title, records in [
        ("Lowest-confidence examples", low_confidence),
        ("Missed-object examples", missed),
        ("False-positive examples", false_positive),
    ]:
        st.markdown(f"### {section_title}")
        if not records:
            st.info("No matching examples were found for this bucket.")
            continue
        for record in records:
            with st.expander(f"Image {record['image_id']} | F1={record['f1']} | TP={record['tp']} FP={record['fp']} FN={record['fn']}"):
                st.write(record)
                side_path = record.get("side_by_side")
                if side_path and Path(side_path).exists():
                    st.image(side_path, use_container_width=True)


def render_training_curves(bundle: dict[str, Any]) -> None:
    history = history_frame(bundle["training_history"])
    if history.empty:
        st.info("Training history is not available yet.")
        return
    st.plotly_chart(training_curves_figure(history), use_container_width=True)
    st.plotly_chart(validation_metrics_figure(history), use_container_width=True)


def render_how_detr_works() -> None:
    render_detr_diagram()
    render_info_cards(
        [
            {
                "title": "CNN backbone",
                "body": "A ResNet converts pixels into semantic feature maps before the transformer sees the image.",
            },
            {
                "title": "Transformer encoder",
                "body": "Encoder self-attention shares context globally, which helps a glove query borrow evidence from nearby sleeves or hands.",
            },
            {
                "title": "Transformer decoder",
                "body": "The decoder updates each object query through self-attention across queries and cross-attention back to the encoded image.",
            },
            {
                "title": "Object queries",
                "body": "Queries are not anchors. They are learned slots that compete to explain the objects in a scene.",
            },
            {
                "title": "Hungarian matching",
                "body": "During training, each ground-truth object is matched to one prediction. That one-to-one assignment is why DETR behaves like set prediction.",
            },
            {
                "title": "Why DETR feels elegant",
                "body": "There is no anchor engineering or NMS-heavy post-processing, but the global assignment objective can make optimization slower than older detectors.",
            },
        ],
        columns_per_row=3,
    )


def main() -> None:
    st.sidebar.title("Run Navigator")
    run_dir = choose_run_dir()
    if run_dir is None:
        st.warning("No runs were found under outputs/runs. Train the model first.")
        return

    bundle = load_run_bundle(run_dir)
    tabs = st.tabs(
        [
            "Overview",
            "Example Gallery",
            "Upload Your Own Image",
            "Failure Analysis",
            "Training Curves",
            "How DETR Works",
        ]
    )

    with tabs[0]:
        render_overview(bundle, run_dir)
    with tabs[1]:
        render_example_gallery(run_dir, bundle)
    with tabs[2]:
        render_upload_tab(run_dir, bundle)
    with tabs[3]:
        render_failure_analysis(bundle)
    with tabs[4]:
        render_training_curves(bundle)
    with tabs[5]:
        render_how_detr_works()


if __name__ == "__main__":
    main()
