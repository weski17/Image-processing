"""Histogram analysis and segmentation.

The script:

(a) computes and plots the 1D histogram of a grayscale image,
(b) computes and plots the 2D histogram of the blue and green channels,
(c) thresholds a region of the 2D histogram that the user selects.

Author: Wael Eskeif
"""

from __future__ import annotations

import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt


def compute_histogram(image_gray: np.ndarray) -> np.ndarray:
    """Compute the 1D histogram of a grayscale image.

    Args:
        image_gray: Grayscale image with two dimensions (rows, cols).

    Returns:
        Array of size 256 with the pixel count per gray value.

    Raises:
        ValueError: If the image does not have exactly two dimensions.
    """
    if len(image_gray.shape) != 2:
        raise ValueError("The provided image is not a grayscale image with two dimensions.")

    rows, cols = image_gray.shape
    histogram = np.zeros(256, dtype=int)

    for row in range(rows):
        for col in range(cols):
            pixel_value = image_gray[row, col]
            histogram[pixel_value] += 1

    return histogram


def visualize_histogram(histogram: np.ndarray) -> None:
    """Plot a 1D histogram of a grayscale image.

    Args:
        histogram: 1D histogram array of size 256.
    """
    plt.figure()
    plt.title('1D Histogram of the Grayscale Image')
    plt.xlabel('Pixel Value')
    plt.ylabel('Number of Pixels')
    plt.bar(range(256), histogram, color='black')
    plt.xlim([0, 256])
    plt.show()


def compute_histogram_2d(image_color: np.ndarray) -> np.ndarray:
    """Compute a 2D histogram of the blue and green channels.

    Args:
        image_color: Colour image in BGR format.

    Returns:
        256x256 array, indexed by ``[blue, green]``.

    Raises:
        ValueError: If the image is None.
    """
    if image_color is None:
        raise ValueError("Image could not be loaded")

    image_rgb = cv.cvtColor(image_color, cv.COLOR_BGR2RGB)
    blue_channel = image_rgb[:, :, 2]
    green_channel = image_rgb[:, :, 1]

    image_height, image_width = blue_channel.shape
    histogram_2d = np.zeros((256, 256), dtype=int)

    for row in range(image_height):
        for col in range(image_width):
            blue_value = blue_channel[row, col]
            green_value = green_channel[row, col]
            histogram_2d[blue_value, green_value] += 1

    return histogram_2d


def visualize_histogram_2d(histogram_2d: np.ndarray) -> None:
    """Plot a 2D histogram of the blue and green channels.

    Args:
        histogram_2d: 2D histogram array of size 256x256.
    """
    plt.imshow(histogram_2d, interpolation='nearest', extent=[0, 256, 0, 256],
               aspect='auto', origin='lower')
    plt.title('2D Histogram of Blue and Green Channels')
    # The array is indexed [blue, green], so columns (the x axis) are green.
    plt.xlabel('Green Channel')
    plt.ylabel('Blue Channel')
    plt.colorbar()
    plt.show()


def segment_histogram(histogram: np.ndarray) -> None:
    """Let the user select a region of the 2D histogram and threshold it.

    Bins with more than 100 pixels are shown in white.

    Args:
        histogram: 2D histogram array.

    Raises:
        ValueError: If the histogram is None.
    """
    if histogram is None:
        raise ValueError("The provided histogram is invalid.")

    max_value = np.max(histogram)
    if max_value == 0:
        print("Histogram maximum value is zero, unable to normalize.")
        return

    image_for_display = np.uint8(255 * histogram / max_value)

    cv.namedWindow('Histogram Display', cv.WINDOW_NORMAL)
    cv.imshow('Histogram Display', image_for_display)
    cv.waitKey(1)
    roi = cv.selectROI('Histogram Display', image_for_display, showCrosshair=True)
    cv.destroyAllWindows()

    if roi == (0, 0, 0, 0):
        print("No region was selected.")
        return

    x, y, width, height = map(int, roi)
    extracted_region = histogram[y:y+height, x:x+width]
    rows, cols = extracted_region.shape
    segmented_region = np.zeros((rows, cols), dtype=np.uint8)
    threshold_value = 100

    for row in range(rows):
        for col in range(cols):
            segmented_region[row, col] = (
                255 if extracted_region[row, col] > threshold_value else 0
            )

    cv.namedWindow('Segmentation Result', cv.WINDOW_NORMAL)
    cv.imshow('Segmentation Result', cv.resize(segmented_region, (200, 200)))
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    image_color = cv.imread('beach.jpg')
    if image_color is None:
        raise ValueError("No image provided. Please provide a valid image.")

    image_gray = cv.cvtColor(image_color, cv.COLOR_BGR2GRAY)

    # (a) 1D histogram
    histogram = compute_histogram(image_gray)
    visualize_histogram(histogram)

    # (b) 2D histogram
    histogram_2d = compute_histogram_2d(image_color)
    visualize_histogram_2d(histogram_2d)

    # (c) Segmentation
    segment_histogram(histogram_2d)
