"""Edge detector, compared with OpenCV and with synthetic ground truth."""

import math
import unittest

import cv2 as cv
import numpy as np

import helpers

canny = helpers.load("detection/canny_filter.py")
LION = cv.imread(str(helpers.ROOT / "detection/lion.jpeg"), cv.IMREAD_GRAYSCALE)
CROP = LION[150:450, 250:650]


def detect(image):
    """Run all four steps of the detector with the thresholds of the script."""
    smooth = canny.apply_binomial_filter(image, canny.binomial_filter())
    magnitude, direction = canny.apply_sobel_filter(smooth)
    thin = canny.non_max_suppression(magnitude, direction)
    return canny.hysteresis(thin, 100, 200)


def share_near(points, others):
    """Share of ``points`` that have a pixel of ``others`` within one pixel."""
    grown = cv.dilate(others.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (points & grown).sum() / max(points.sum(), 1)


class CannyTest(unittest.TestCase):

    def test_sobel_matches_opencv(self):
        smooth = canny.apply_binomial_filter(CROP, canny.binomial_filter())
        magnitude, _ = canny.apply_sobel_filter(smooth)
        expected = np.hypot(cv.Sobel(smooth, cv.CV_64F, 1, 0),
                            cv.Sobel(smooth, cv.CV_64F, 0, 1))
        self.assertGreater(magnitude.max(), 255)
        np.testing.assert_allclose(magnitude[1:-1, 1:-1], expected[1:-1, 1:-1], rtol=1e-6)

    def test_suppression_along_both_diagonals(self):
        rows, cols = np.indices((21, 21))
        for degrees, distance in ((45, rows + cols - 20), (135, rows - cols)):
            with self.subTest(degrees=degrees):
                ridge = np.maximum(0, 100 - 30 * np.abs(distance)).astype(np.float32)
                direction = np.full(ridge.shape, math.radians(degrees))
                kept = canny.non_max_suppression(ridge, direction) > 0
                inner = np.zeros_like(kept)
                inner[1:-1, 1:-1] = True
                self.assertTrue(kept[inner & (distance == 0)].all())
                self.assertFalse(kept[np.abs(distance) > 1].any())

    def test_hysteresis_follows_weak_chains_in_every_direction(self):
        image = np.zeros((12, 12), np.float32)
        chain = [(k, k) for k in range(2, 8)]
        for pixel in chain:
            image[pixel] = 150          # weak, leading up and to the left
        image[8, 8] = 250               # strong end of the chain
        image[2, 9] = 150               # weak, not connected to anything strong
        image[0, 0] = 90                # below the low threshold
        result = canny.hysteresis(image, 100, 200)
        self.assertEqual(sorted(map(tuple, np.argwhere(result))), chain + [(8, 8)])
        self.assertEqual(set(np.unique(result)), {0.0, 255.0})

    def test_uniform_image_has_no_edges(self):
        self.assertEqual((detect(np.full((60, 80), 200, np.uint8)) > 0).sum(), 0)

    def test_edges_of_a_disk(self):
        image = np.zeros((120, 120), np.uint8)
        cv.circle(image, (60, 60), 35, 200, -1)
        edges = detect(image) > 0
        rows, cols = np.nonzero(edges)
        self.assertLess(np.abs(np.hypot(rows - 60, cols - 60) - 35).max(), 2.0)
        for angle in np.linspace(0, 2 * math.pi, 72, endpoint=False):
            row, col = round(60 + 35 * math.sin(angle)), round(60 + 35 * math.cos(angle))
            self.assertTrue(edges[row - 2:row + 3, col - 2:col + 3].any())

    def test_edges_match_opencv(self):
        smooth = canny.apply_binomial_filter(CROP, canny.binomial_filter())
        expected = cv.Canny(cv.Sobel(smooth, cv.CV_16S, 1, 0), cv.Sobel(smooth, cv.CV_16S, 0, 1),
                            100, 200, L2gradient=True) > 0
        actual = detect(CROP) > 0
        inner = (slice(4, -4), slice(4, -4))
        self.assertGreater(share_near(actual[inner], expected[inner]), 0.98)
        self.assertGreater(share_near(expected[inner], actual[inner]), 0.98)

    def test_script_shows_edges(self):
        with helpers.headless_gui() as gui:
            helpers.run_script("detection/canny_filter.py")
        result = helpers.shown_images(gui)["Hysteresis Result"]
        self.assertGreater((result > 0).sum(), 1000)


if __name__ == "__main__":
    unittest.main()
