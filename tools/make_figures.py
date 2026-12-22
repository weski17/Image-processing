"""Create the figures in docs/assets/results/ from the input images.

Except for the Hough figure, which uses a generated image, every picture comes
from what the lab scripts themselves pass to ``imshow``. The two histogram plots are redrawn with OpenCV from the data the script passes to
matplotlib. Mouse input is simulated: the seed pixel of lab 3 and the region of
lab 1 are fixed below.

Run from the repository root: ``python tools/make_figures.py``
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))

import helpers  # noqa: E402

OUTPUT = helpers.ROOT / "docs/assets/results"
SEED = (250, 160)                   # (x, y) of the click into the hand
HISTOGRAM_REGION = (0, 0, 256, 256)  # (x, y, width, height): the whole histogram
PANEL_HEIGHT = 420


def panel(image: np.ndarray, title: str) -> np.ndarray:
    """Scale an image to the panel height and put a title above it."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    width = round(image.shape[1] * PANEL_HEIGHT / image.shape[0])
    image = cv.resize(image, (width, PANEL_HEIGHT), interpolation=cv.INTER_AREA)
    band = np.full((44, width, 3), 255, np.uint8)
    cv.putText(band, title, (8, 29), cv.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1,
               cv.LINE_AA)
    return np.vstack([band, image])


def save(name: str, panels: list[np.ndarray]) -> None:
    """Write the panels side by side into one PNG."""
    gap = np.full((panels[0].shape[0], 16, 3), 255, np.uint8)
    row = [part for item in panels for part in (item, gap)][:-1]
    cv.imwrite(str(OUTPUT / name), np.hstack(row), [cv.IMWRITE_PNG_COMPRESSION, 9])


def bar_chart(counts: np.ndarray) -> np.ndarray:
    """Draw the 1D histogram as black bars."""
    chart = np.full((PANEL_HEIGHT, 560, 3), 255, np.uint8)
    for value, count in enumerate(counts):
        left = 24 + 2 * value
        top = 390 - round(370 * count / counts.max())
        cv.rectangle(chart, (left, top), (left + 1, 390), (0, 0, 0), -1)
    for value in (0, 128, 255):
        cv.putText(chart, str(value), (16 + 2 * value, 410), cv.FONT_HERSHEY_SIMPLEX, 0.45,
                   (0, 0, 0), 1, cv.LINE_AA)
    return chart


def heat_map(counts: np.ndarray) -> np.ndarray:
    """Draw the 2D histogram on a logarithmic scale, green across and blue up."""
    scaled = np.uint8(255 * np.log1p(counts) / np.log1p(counts.max()))
    colored = cv.applyColorMap(scaled[::-1], cv.COLORMAP_VIRIDIS)
    plot = cv.resize(colored, (384, 384), interpolation=cv.INTER_NEAREST)
    canvas = np.full((PANEL_HEIGHT, 420, 3), 255, np.uint8)
    canvas[4:388, 32:416] = plot
    cv.putText(canvas, "green ->", (180, 410), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
               cv.LINE_AA)
    label = np.full((24, 80, 3), 255, np.uint8)
    cv.putText(label, "blue ->", (6, 16), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
               cv.LINE_AA)
    canvas[150:230, 4:28] = cv.rotate(label, cv.ROTATE_90_COUNTERCLOCKWISE)
    return canvas


def histogram_figure() -> None:
    """Lab 1: both histograms and the thresholded region."""
    with helpers.headless_gui() as gui:
        gui["selectROI"].return_value = HISTOGRAM_REGION
        pyplot = helpers.run_script("histogram/histogram.py")
    original = cv.imread(str(helpers.ROOT / "histogram/beach.jpg"))
    segmented = cv.resize(helpers.shown_images(gui)["Segmentation Result"],
                          (PANEL_HEIGHT, PANEL_HEIGHT), interpolation=cv.INTER_NEAREST)
    save("lab1_histogram.png", [
        panel(original, "Input"),
        panel(bar_chart(pyplot.bar.call_args.args[1]), "1D gray value histogram"),
        panel(heat_map(pyplot.imshow.call_args.args[0]), "2D histogram (log scale)"),
        panel(segmented, "Bins with more than 100 pixels"),
    ])


def detection_figures() -> None:
    """Lab 2: the edge detector and the Hough transform."""
    original = cv.imread(str(helpers.ROOT / "detection/lion.jpeg"))
    with helpers.headless_gui() as gui:
        helpers.run_script("detection/canny_filter.py")
    edges = helpers.shown_images(gui)["Hysteresis Result"]
    save("lab2_canny.png", [panel(original, "Input"), panel(edges, "canny_filter.py")])
    hough_figure()


def hough_figure() -> None:
    """Lab 2: circle detection on a generated image with three known circles.

    The lion photo has no clear circles, so a drawn image shows the result better.
    """
    spec = importlib.util.spec_from_file_location(
        "hough_transform", helpers.ROOT / "detection/hough_transform.py")
    hough = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hough)

    image = np.full((260, 420), 40, np.uint8)
    for center, radius in (((80, 90), 22), ((200, 165), 30), ((330, 100), 26)):
        cv.circle(image, center, radius, 220, -1)
    noise = np.random.default_rng(0).normal(0, 8, image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)

    result = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    for row, col, radius in hough.hough_circles(image, 20, 30):
        cv.circle(result, (col, row), radius, (0, 0, 200), 2)
    save("lab2_hough.png", [panel(image, "Generated test image"),
                            panel(result, "hough_transform.py")])


def segmentation_figure() -> None:
    """Lab 3: mask, closing and skeleton after one click."""
    with helpers.headless_gui() as gui:
        def click(_delay: int) -> None:
            on_mouse = gui["setMouseCallback"].call_args.args[1]
            on_mouse(cv.EVENT_LBUTTONDOWN, *SEED, 0, None)

        gui["waitKey"].side_effect = click
        helpers.run_script("segmentation/segmentation.py")
    shown = helpers.shown_images(gui)
    original = cv.imread(str(helpers.ROOT / "segmentation/hand.jpeg"))
    save("lab3_segmentation.png", [
        panel(original, "Input"),
        panel(shown["Segmented Image"], "Region growing"),
        panel(shown["Closed Image"], "Closing"),
        panel(shown["Skeletonized Image"], "Skeleton"),
    ])


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    histogram_figure()
    detection_figures()
    segmentation_figure()
