"""Hand segmentation and skeletonization.

Click on a pixel of the displayed image to start region growing from it. The
script then shows the segmented mask, the mask after morphological closing and
its skeleton.

Author: Wael Eskeif
"""

from __future__ import annotations

import sys

import cv2 as cv
import numpy as np


def region_growing(image_gray: np.ndarray, seed_point: tuple[int, int],
                   local_threshold: int, max_pixels: int) -> np.ndarray:
    """Segment a grayscale image by region growing.

    Starting at the seed, 4-connected neighbours are added while their gray
    value differs from the seed value by less than ``local_threshold``.

    Args:
        image_gray: Grayscale input image.
        seed_point: Start pixel as ``(row, column)``.
        local_threshold: Maximum gray value difference to the seed (exclusive).
        max_pixels: Maximum number of segmented pixels.

    Returns:
        Binary mask with segmented pixels set to 255.
    """
    rows, cols = image_gray.shape
    segmented = np.zeros_like(image_gray, dtype=np.uint8)
    # A Python int, so that the difference below cannot wrap around in uint8.
    seed_gray_value = int(image_gray[seed_point[0], seed_point[1]])
    queue = [seed_point]
    num_segmented_pixels = 0

    while queue and num_segmented_pixels < max_pixels:
        row, col = queue.pop(0)
        # A pixel can be queued several times before it is marked.
        if segmented[row, col] == 0:
            segmented[row, col] = 255
            num_segmented_pixels += 1

            for row_offset, col_offset in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                next_row, next_col = row + row_offset, col + col_offset
                if (0 <= next_row < rows and 0 <= next_col < cols
                        and segmented[next_row, next_col] == 0):
                    if abs(int(image_gray[next_row, next_col])
                           - seed_gray_value) < local_threshold:
                        queue.append((next_row, next_col))

    return segmented


def dilate(binary_image: np.ndarray, struct_element: np.ndarray) -> np.ndarray:
    """Dilate a binary image with the given structuring element.

    Args:
        binary_image: Binary input image (0 or 255).
        struct_element: Structuring element with odd side lengths.

    Returns:
        The dilated image.
    """
    rows, cols = binary_image.shape
    output_image = np.zeros_like(binary_image)
    kernel_rows, kernel_cols = struct_element.shape
    half_rows, half_cols = kernel_rows // 2, kernel_cols // 2

    for row in range(rows):
        for col in range(cols):
            max_value = 0
            for row_offset in range(-half_rows, half_rows + 1):
                for col_offset in range(-half_cols, half_cols + 1):
                    next_row, next_col = row + row_offset, col + col_offset
                    if 0 <= next_row < rows and 0 <= next_col < cols:
                        if struct_element[row_offset + half_rows, col_offset + half_cols]:
                            max_value = max(max_value, binary_image[next_row, next_col])
            output_image[row, col] = max_value

    return output_image


def erode(binary_image: np.ndarray, struct_element: np.ndarray) -> np.ndarray:
    """Erode a binary image with the given structuring element.

    Neighbours outside the image are ignored.

    Args:
        binary_image: Binary input image (0 or 255).
        struct_element: Structuring element with odd side lengths.

    Returns:
        The eroded image.
    """
    rows, cols = binary_image.shape
    output_image = np.zeros_like(binary_image)
    kernel_rows, kernel_cols = struct_element.shape
    half_rows, half_cols = kernel_rows // 2, kernel_cols // 2

    for row in range(rows):
        for col in range(cols):
            min_value = 255
            fits = True
            for row_offset in range(-half_rows, half_rows + 1):
                for col_offset in range(-half_cols, half_cols + 1):
                    next_row, next_col = row + row_offset, col + col_offset
                    if 0 <= next_row < rows and 0 <= next_col < cols:
                        if (struct_element[row_offset + half_rows, col_offset + half_cols]
                                and binary_image[next_row, next_col] == 0):
                            fits = False
                            break
                if not fits:
                    break
            if fits:
                output_image[row, col] = 255

    return output_image


def close_image(binary_image: np.ndarray, struct_element: np.ndarray) -> np.ndarray:
    """Apply morphological closing (dilation, then erosion) to a binary image."""
    dilated = dilate(binary_image, struct_element)
    closed = erode(dilated, struct_element)
    return closed


def skeletonize(binary_image: np.ndarray) -> np.ndarray:
    """Compute the morphological skeleton of a binary image.

    Args:
        binary_image: Binary input image (0 or 255).

    Returns:
        The skeleton. It is thin but not necessarily connected.
    """
    skeleton = np.zeros_like(binary_image)
    remaining = binary_image.copy()
    element = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))

    while True:
        eroded = cv.erode(remaining, element)
        opened = cv.dilate(eroded, element)
        difference = remaining - opened
        skeleton = skeleton | difference
        remaining = eroded
        if cv.countNonZero(remaining) == 0:
            break

    return skeleton


def on_mouse_click(event: int, x: int, y: int, flags: int, param: object) -> None:
    """Segment, close and skeletonize the object at the clicked pixel."""
    global image_gray
    if event == cv.EVENT_LBUTTONDOWN:
        segmented_image = region_growing(image_gray, (y, x), 70, 100000)
        struct_element = np.ones((3, 3), np.uint8)
        closed_image = close_image(segmented_image, struct_element)
        skeletonized_image = skeletonize(closed_image)

        cv.imshow('Segmented Image', segmented_image)
        cv.imshow('Closed Image', closed_image)
        cv.imshow('Skeletonized Image', skeletonized_image)


if __name__ == "__main__":
    image = cv.imread('hand.jpeg')
    if image is None:
        print("Error loading image.")
        sys.exit(1)
    image_gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    cv.namedWindow('image')
    cv.setMouseCallback('image', on_mouse_click)
    cv.imshow('image', image_gray)
    cv.waitKey(0)
    cv.destroyAllWindows()
