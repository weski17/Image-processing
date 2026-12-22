"""Hough transform, checked against circles with known position and radius."""

import math
import unittest

import cv2 as cv
import numpy as np

import helpers

hough = helpers.load("detection/hough_transform.py")

# (row, column, radius)
CIRCLES = [(60, 60, 22), (130, 150, 28), (70, 250, 25)]


def drawn_circles(noisy):
    """Return an image with the circles of ``CIRCLES``, optionally with noise."""
    image = np.zeros((200, 320), np.uint8)
    for row, col, radius in CIRCLES:
        cv.circle(image, (col, row), radius, 255, -1)
    if noisy:
        noise = np.random.default_rng(0).normal(0, 8, image.shape)
        blurred = cv.GaussianBlur(image, (5, 5), 1) * 0.7 + 40
        image = np.clip(blurred + noise, 0, 255).astype(np.uint8)
    return image


class HoughTest(unittest.TestCase):

    def test_taylor_series_match_math(self):
        for degrees in range(-360, 721, 5):
            angle = math.radians(degrees)
            self.assertAlmostEqual(hough.taylor_sin(angle), math.sin(angle), places=6)
            self.assertAlmostEqual(hough.taylor_cos(angle), math.cos(angle), places=6)

    def test_finds_exactly_the_drawn_circles(self):
        for noisy in (False, True):
            with self.subTest(noisy=noisy):
                found = hough.hough_circles(drawn_circles(noisy), 20, 30)
                self.assertEqual(len(found), len(CIRCLES), found)
                for truth in CIRCLES:
                    error = min(max(abs(a - b) for a, b in zip(circle, truth)) for circle in found)
                    self.assertLessEqual(error, 1)

    def test_one_circle_per_neighbourhood(self):
        accumulator = np.zeros((100, 100, 3), np.int32)
        accumulator[40, 40, 1] = 15
        accumulator[41, 42, 0] = 12     # next to the first peak
        accumulator[40, 40, 2] = 9      # concentric with the first peak
        accumulator[80, 80, 0] = 7
        accumulator[10, 90, 0] = 5      # not above the threshold
        self.assertEqual(hough.suppress_non_maxima(accumulator, 20, 5),
                         [(40, 40, 21), (80, 80, 20)])

    def test_script_draws_circles(self):
        with helpers.headless_gui() as gui:
            helpers.run_script("detection/hough_transform.py")
        original = cv.imread(str(helpers.ROOT / "detection/lion.jpeg"))
        self.assertTrue((helpers.shown_images(gui)["Detected Circles"] != original).any())

    def test_missing_image_is_an_error(self):
        self.assertEqual(helpers.exit_code_without_inputs("detection/hough_transform.py"), 1)


if __name__ == "__main__":
    unittest.main()
