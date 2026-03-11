from __future__ import annotations

# Requires: `pip install playwright` and `python -m playwright install chromium`.

import argparse
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


TAB_SPECS = [
    ("Overview", "01-overview.png"),
    ("Example Gallery", "02-example-gallery.png"),
    ("Upload Your Own Image", "03-upload-your-own-image.png"),
    ("Failure Analysis", "04-failure-analysis.png"),
    ("Training Curves", "05-training-curves.png"),
    ("How DETR Works", "06-how-detr-works.png"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture screenshots for each Streamlit app tab.")
    parser.add_argument("--url", default="http://127.0.0.1:8502")
    parser.add_argument("--output-dir", default="docs/screenshots")
    parser.add_argument("--upload-image", required=True)
    return parser.parse_args()


def wait_for_app_ready(page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle")
    page.get_by_role("tab", name="Overview").wait_for(timeout=60_000)
    page.wait_for_timeout(1_500)


def inject_capture_css(page) -> None:
    page.add_style_tag(
        content="""
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }

        [data-testid="stAppViewBlockContainer"] {
            padding-top: 1.25rem !important;
            max-width: 1440px !important;
        }
        """
    )


def screenshot_page(page, path: Path) -> None:
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(600)
    page.screenshot(path=str(path))


def click_tab(page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(1_000)


def wait_for_tab_content(page, tab_name: str) -> None:
    if tab_name == "Overview":
        page.get_by_text("DETR Object Detection Demo").wait_for(timeout=60_000)
    elif tab_name == "Example Gallery":
        page.get_by_text("Ground-truth objects").wait_for(timeout=60_000)
    elif tab_name == "Upload Your Own Image":
        page.get_by_text("Upload an image").wait_for(timeout=60_000)
    elif tab_name == "Failure Analysis":
        page.get_by_text("Lowest-confidence examples").wait_for(timeout=60_000)
    elif tab_name == "Training Curves":
        page.wait_for_timeout(2_500)
    elif tab_name == "How DETR Works":
        page.wait_for_timeout(2_000)


def populate_upload_tab(page, upload_image: Path) -> None:
    file_input = page.locator('input[type="file"]').first
    file_input.set_input_files(str(upload_image))
    page.get_by_role("button", name="Download annotated image").wait_for(timeout=60_000)
    page.wait_for_timeout(1_500)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    upload_image = Path(args.upload_image)
    if not upload_image.exists():
        raise FileNotFoundError(f"Upload image not found: {upload_image}")
    env_lib_dir = str(Path(sys.prefix) / "lib")
    existing_ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = (
        env_lib_dir if not existing_ld_library_path else f"{env_lib_dir}:{existing_ld_library_path}"
    )

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1720, "height": 2200}, device_scale_factor=1)

        wait_for_app_ready(page, args.url)
        inject_capture_css(page)

        for tab_name, filename in TAB_SPECS:
            click_tab(page, tab_name)
            wait_for_tab_content(page, tab_name)
            if tab_name == "Upload Your Own Image":
                populate_upload_tab(page, upload_image)
            screenshot_page(page, output_dir / filename)

        browser.close()


if __name__ == "__main__":
    main()
