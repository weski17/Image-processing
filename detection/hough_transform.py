"""Circle detection with a self-written Hough transform.

Edges come from OpenCV's Canny detector. Sine and cosine are approximated with
a Taylor series, every edge pixel votes for circle centres in a
three-dimensional accumulator (row, column, radius), and non-maximum
suppression keeps one circle per centre.

Author: Wael Eskeif
"""

from __future__ import annotations

import math
import sys

import cv2 as cv
import numpy as np


def prepare_image(image_path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load an image and convert it to grayscale.

    Args:
        image_path: Path to the input image.

    Returns:
        The grayscale image and the original colour image, or ``(None, None)``
        if the image cannot be loaded.
    """
    original_image = cv.imread(image_path)
    if original_image is None:
        print(f"Error: Unable to load image at {image_path}")
        return None, None
    gray_image = cv.cvtColor(original_image, cv.COLOR_BGR2GRAY)
    return gray_image, original_image


def deg_to_rad(degrees: float) -> float:
    """Convert degrees to radians."""
    return degrees * math.pi / 180


def taylor_sin(x: float, num_terms: int = 10) -> float:
    """Approximate the sine of ``x`` (radians) with a Taylor series."""
    # The series converges quickly only near 0, so reduce x to [-pi, pi].
    x = math.remainder(x, 2 * math.pi)
    result = 0
    sign = 1
    for power in range(1, num_terms*2, 2):
        term = sign * (x**power) / math.factorial(power)
        result += term
        sign *= -1
    return result


def taylor_cos(x: float, num_terms: int = 10) -> float:
    """Approximate the cosine of ``x`` (radians) with a Taylor series."""
    x = math.remainder(x, 2 * math.pi)
    result = 1
    sign = -1
    for power in range(2, num_terms*2, 2):
        term = sign * (x**power) / math.factorial(power)
        result += term
        sign *= -1
    return result


def suppress_non_maxima(accumulator: np.ndarray, min_radius: int,
                        vote_threshold: int) -> list[tuple[int, int, int]]:
    """Keep the strongest circle in each neighbourhood of the accumulator.

    Candidates are visited from most to fewest votes. A candidate is dropped if
    its centre is closer than ``min_radius`` to the centre of a circle that was
    already kept, so concentric circles are reported once.

    Args:
        accumulator: Votes indexed by ``[row, column, radius - min_radius]``.
        min_radius: Radius that belongs to the first accumulator layer.
        vote_threshold: A circle needs more votes than this.

    Returns:
        A list of ``(row, column, radius)`` tuples, strongest first.
    """
    candidates = np.argwhere(accumulator > vote_threshold)
    votes = accumulator[tuple(candidates.T)]
    taken = np.zeros(accumulator.shape[:2], dtype=np.uint8)

    max_circles = []
    for index in np.argsort(-votes, kind="stable"):
        row, col, radius_index = (int(value) for value in candidates[index])
        if not taken[row, col]:
            max_circles.append((row, col, radius_index + min_radius))
            cv.circle(taken, (col, row), min_radius - 1, 1, -1)

    return max_circles


def hough_circles(image: np.ndarray, min_radius: int, max_radius: int,
                  vote_threshold: int = 5) -> list[tuple[int, int, int]]:
    """Detect circles with a Hough transform.

    Args:
        image: Grayscale or BGR image.
        min_radius: Smallest radius to search for, in pixels.
        max_radius: Largest radius to search for, in pixels.
        vote_threshold: A circle needs more votes than this (18 angles vote).

    Returns:
        A list of ``(row, column, radius)`` tuples, strongest first.
    """
    if len(image.shape) == 3:
        image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    edges = cv.Canny(image, 100, 200)

    rows, cols = edges.shape

    num_radii = max_radius - min_radius + 1
    accumulator = np.zeros((rows, cols, num_radii), dtype=np.int32)

    # The offsets from an edge pixel to its candidate centres are the same for
    # every pixel, so they are computed once.
    offsets = []
    for radius in range(min_radius, max_radius + 1):
        # Sampling every 20 degrees gives 18 votes per radius.
        for theta_deg in range(0, 360, 20):
            theta_rad = deg_to_rad(theta_deg)
            offsets.append((radius - min_radius,
                            round(radius * taylor_cos(theta_rad)),
                            round(radius * taylor_sin(theta_rad))))

    for row in range(rows):
        for col in range(cols):
            if edges[row, col] > 0:
                for radius_index, row_offset, col_offset in offsets:
                    center_row = row - row_offset
                    center_col = col - col_offset
                    if 0 <= center_row < rows and 0 <= center_col < cols:
                        accumulator[center_row, center_col, radius_index] += 1

    return suppress_non_maxima(accumulator, min_radius, vote_threshold)


def visualize_circles(original_image: np.ndarray,
                      circles: list[tuple[int, int, int]]) -> None:
    """Draw the detected circles on the original image and show it.

    Args:
        original_image: The original colour image; it is modified in place.
        circles: ``(row, column, radius)`` tuples.
    """
    for row, col, radius in circles:
        cv.circle(original_image, (col, row), radius, (0, 0, 200), 2)
    cv.imshow('Detected Circles', original_image)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    gray_image, original_image = prepare_image("lion.jpeg")
    if gray_image is None or original_image is None:
        sys.exit(1)
    min_radius = 20
    max_radius = 30
    # The fur and leaves give many random votes, so ask for more than for a
    # clean image: 13 of the 18 sampled angles.
    circles = hough_circles(gray_image, min_radius, max_radius, vote_threshold=13)
    visualize_circles(original_image, circles)
