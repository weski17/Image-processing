"""Step-by-step Canny edge detector.

The steps are:

1. Binomial filtering to smooth the image.
2. Sobel filtering to compute gradient magnitudes and directions.
3. Non-maximum suppression to thin edges.
4. Hysteresis thresholding to connect strong and weak edges.

Author: Wael Eskeif
"""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np


def binomial_filter() -> np.ndarray:
    """Generate a 5x5 binomial filter kernel.

    Returns:
        A 5x5 binomial filter kernel normalized to sum to 1.
    """
    coefficients = np.array([1, 4, 6, 4, 1])
    kernel = np.zeros((5, 5))
    for row in range(5):
        for col in range(5):
            kernel[row, col] = (coefficients[row] * coefficients[col]) / 256
    return kernel


def apply_binomial_filter(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a binomial filter to a grayscale image.

    Border pixels without a full neighbourhood keep their original value; a
    zero border would show up as a false edge around the image.

    Args:
        image: Input grayscale image.
        kernel: 5x5 binomial filter kernel.

    Returns:
        Filtered grayscale image.
    """
    kernel_size = kernel.shape[0]
    half_size = kernel_size // 2
    rows, cols = image.shape
    filtered_image = image.copy()

    for row in range(half_size, rows - half_size):
        for col in range(half_size, cols - half_size):
            region = image[row - half_size:row + half_size + 1,
                           col - half_size:col + half_size + 1]
            filtered_image[row, col] = (kernel * region).sum()

    return filtered_image


def apply_sobel_filter(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply Sobel filters to compute gradient magnitude and direction.

    Args:
        image: Input grayscale image.

    Returns:
        Gradient magnitude and gradient direction (radians).
    """
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    # Gradients are signed and can exceed 255, so they must not be stored as uint8.
    sobel_x = np.zeros(image.shape, dtype=np.float64)
    sobel_y = np.zeros(image.shape, dtype=np.float64)

    for row in range(1, image.shape[0] - 1):
        for col in range(1, image.shape[1] - 1):
            region = image[row - 1:row + 2, col - 1:col + 2]
            sobel_x[row, col] = np.sum(region * kernel_x)
            sobel_y[row, col] = np.sum(region * kernel_y)

    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2).astype(np.float32)
    gradient_direction = np.arctan2(sobel_y, sobel_x)

    return gradient_magnitude, gradient_direction


def convert_to_degrees_and_limit(angle_rad: float) -> float:
    """Convert an angle from radians to degrees in the range [0, 180).

    Args:
        angle_rad: Angle in radians.

    Returns:
        Angle in degrees in the range [0, 180).
    """
    angle_deg = angle_rad * (180 / math.pi)
    return angle_deg % 180


def non_max_suppression(gradient_magnitude: np.ndarray,
                        gradient_direction: np.ndarray) -> np.ndarray:
    """Thin edges by suppressing pixels that are not local maxima.

    Args:
        gradient_magnitude: Gradient magnitude image.
        gradient_direction: Gradient direction image in radians.

    Returns:
        Thinned edge image.
    """
    rows, cols = gradient_magnitude.shape
    output = np.zeros_like(gradient_magnitude)

    # Rows grow downwards, so 45 degrees points to the lower right.
    for row in range(1, rows - 1):
        for col in range(1, cols - 1):
            current_angle = convert_to_degrees_and_limit(gradient_direction[row, col])
            neighbor_a = neighbor_b = 255

            if (0 <= current_angle < 22.5) or (157.5 <= current_angle < 180):
                neighbor_a = gradient_magnitude[row, col + 1]
                neighbor_b = gradient_magnitude[row, col - 1]
            elif (22.5 <= current_angle < 67.5):
                neighbor_a = gradient_magnitude[row + 1, col + 1]
                neighbor_b = gradient_magnitude[row - 1, col - 1]
            elif (67.5 <= current_angle < 112.5):
                neighbor_a = gradient_magnitude[row + 1, col]
                neighbor_b = gradient_magnitude[row - 1, col]
            elif (112.5 <= current_angle < 157.5):
                neighbor_a = gradient_magnitude[row + 1, col - 1]
                neighbor_b = gradient_magnitude[row - 1, col + 1]

            if ((gradient_magnitude[row, col] >= neighbor_a)
                    and (gradient_magnitude[row, col] >= neighbor_b)):
                output[row, col] = gradient_magnitude[row, col]

    return output


def hysteresis(image: np.ndarray, low_threshold: float,
               high_threshold: float) -> np.ndarray:
    """Apply hysteresis thresholding to connect strong and weak edges.

    A weak pixel is kept if a chain of 8-connected weak pixels links it to a
    strong pixel; all other weak pixels are removed.

    Args:
        image: Image after non-maximum suppression.
        low_threshold: Lower threshold for edge detection.
        high_threshold: Upper threshold for edge detection.

    Returns:
        Image with edge pixels set to 255.
    """
    rows, cols = image.shape
    output = np.zeros_like(image)

    strong = 255
    weak = 75
    strong_pixels = []

    for row in range(rows):
        for col in range(cols):
            if image[row, col] >= high_threshold:
                output[row, col] = strong
                strong_pixels.append((row, col))
            elif image[row, col] >= low_threshold:
                output[row, col] = weak

    # Follow the edges outwards from the strong pixels, in every direction.
    while strong_pixels:
        row, col = strong_pixels.pop()
        for row_offset in (-1, 0, 1):
            for col_offset in (-1, 0, 1):
                next_row, next_col = row + row_offset, col + col_offset
                if (0 <= next_row < rows and 0 <= next_col < cols
                        and output[next_row, next_col] == weak):
                    output[next_row, next_col] = strong
                    strong_pixels.append((next_row, next_col))

    output[output == weak] = 0

    return output


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale an image to the range [0, 255].

    Args:
        image: Input image.

    Returns:
        Normalized image of type ``uint8``.
    """
    normalized_image = (image - image.min()) / (image.max() - image.min()) * 255
    return normalized_image.astype(np.uint8)


if __name__ == "__main__":
    image_path = "lion.jpeg"
    image_gray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

    if image_gray is None:
        raise FileNotFoundError(f"Image '{image_path}' not found.")

    kernel = binomial_filter()
    filtered_image = apply_binomial_filter(image_gray, kernel)
    gradient_magnitude, gradient_direction = apply_sobel_filter(filtered_image)

    non_max_suppressed = non_max_suppression(gradient_magnitude, gradient_direction)
    hysteresis_image = hysteresis(non_max_suppressed, 100, 200)

    cv.imshow('Hysteresis Result', hysteresis_image)
    cv.waitKey(0)
    cv.destroyAllWindows()
