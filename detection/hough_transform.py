"""Circle detection with a self-written Hough transform.

Edges come from OpenCV's Canny detector. Sine and cosine are approximated with
a Taylor series, and every edge pixel votes for circle centres in a
three-dimensional accumulator (row, column, radius).

See "Known issues" in the README before relying on the output.

Author: Wael Eskeif
"""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np


def prepare_image(image_path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load an image and apply the Canny edge detector to it.

    Args:
        image_path: Path to the input image.

    Returns:
        The edge image and the original colour image, or ``(None, None)`` if
        the image cannot be loaded.
    """
    original_image = cv.imread(image_path)
    if original_image is None:
        print(f"Error: Unable to load image at {image_path}")
        return None, None
    gray_image = cv.cvtColor(original_image, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray_image, threshold1=100, threshold2=200)
    return edges, original_image


def deg_to_rad(degrees: float) -> float:
    """Convert degrees to radians."""
    return degrees * math.pi / 180


def taylor_sin(x: float, num_terms: int = 5) -> float:
    """Approximate the sine of ``x`` (radians) with a Taylor series."""
    result = 0
    sign = 1
    for power in range(1, num_terms*2, 2):
        term = sign * (x**power) / math.factorial(power)
        result += term
        sign *= -1
    return result


def taylor_cos(x: float, num_terms: int = 5) -> float:
    """Approximate the cosine of ``x`` (radians) with a Taylor series."""
    result = 1
    sign = -1
    for power in range(2, num_terms*2, 2):
        term = sign * (x**power) / math.factorial(power)
        result += term
        sign *= -1
    return result


def hough_circles(image: np.ndarray, min_radius: int,
                  max_radius: int) -> list[tuple[int, int, int]]:
    """Detect circles with a Hough transform.

    Args:
        image: Grayscale or BGR image.
        min_radius: Smallest radius to search for, in pixels.
        max_radius: Largest radius to search for, in pixels.

    Returns:
        A list of ``(row, column, radius)`` tuples.
    """
    if len(image.shape) == 3:
        image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    edges = cv.Canny(image, 100, 200)

    rows, cols = edges.shape

    num_radii = max_radius - min_radius + 1
    accumulator = np.zeros((rows, cols, num_radii), dtype=np.int32)

    for row in range(rows):
        for col in range(cols):
            if edges[row, col] > 0:
                for radius in range(min_radius, max_radius + 1):
                    # Sampling every 20 degrees gives 18 votes per radius.
                    for theta_deg in range(0, 360, 20):
                        theta_rad = deg_to_rad(theta_deg)
                        center_row = int(row - radius * taylor_cos(theta_rad))
                        center_col = int(col - radius * taylor_sin(theta_rad))
                        if 0 <= center_row < rows and 0 <= center_col < cols:
                            accumulator[center_row, center_col, radius - min_radius] += 1

    max_circles = []
    vote_threshold = 5
    for row in range(rows):
        for col in range(cols):
            for radius_index in range(num_radii):
                if accumulator[row, col, radius_index] > vote_threshold:
                    max_circles.append((row, col, radius_index + min_radius))

    return max_circles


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
    edge_image, original_image = prepare_image("lion.jpeg")
    if edge_image is None or original_image is None:
        exit(0)
    min_radius = 20
    max_radius = 30
    circles = hough_circles(edge_image, min_radius, max_radius)
    visualize_circles(original_image, circles)
