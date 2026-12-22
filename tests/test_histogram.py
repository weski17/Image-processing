"""Histograms, compared with OpenCV."""

import unittest
from unittest import mock

import cv2 as cv
import numpy as np

import helpers

histogram = helpers.load("histogram/histogram.py")
BEACH = cv.imread(str(helpers.ROOT / "histogram/beach.jpg"))


class HistogramTest(unittest.TestCase):

    def test_1d_histogram_matches_opencv(self):
        gray = cv.cvtColor(BEACH, cv.COLOR_BGR2GRAY)
        expected = cv.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        np.testing.assert_array_equal(histogram.compute_histogram(gray), expected)

    def test_2d_histogram_matches_opencv(self):
        expected = cv.calcHist([BEACH], [0, 1], None, [256, 256], [0, 256, 0, 256])
        np.testing.assert_array_equal(histogram.compute_histogram_2d(BEACH), expected)

    def test_2d_axis_labels_match_the_data(self):
        image = np.full((4, 4, 3), (10, 200, 0), np.uint8)     # blue 10, green 200
        with mock.patch.object(histogram, "plt") as plt:
            histogram.visualize_histogram_2d(histogram.compute_histogram_2d(image))
        row, col = np.argwhere(plt.imshow.call_args.args[0])[0]
        self.assertEqual(plt.imshow.call_args.kwargs["origin"], "lower")
        self.assertEqual((col, plt.xlabel.call_args.args[0]), (200, "Green Channel"))
        self.assertEqual((row, plt.ylabel.call_args.args[0]), (10, "Blue Channel"))

    def test_script_runs_to_the_segmentation(self):
        with helpers.headless_gui() as gui:
            gui["selectROI"].return_value = (0, 0, 256, 256)
            helpers.run_script("histogram/histogram.py")
        result = helpers.shown_images(gui)["Segmentation Result"]
        self.assertEqual(result.shape, (200, 200))
        self.assertTrue(result.any())


if __name__ == "__main__":
    unittest.main()
