"""Region growing and the click handler, compared with OpenCV."""

import unittest

import cv2 as cv
import numpy as np

import helpers

segmentation = helpers.load("segmentation/segmentation.py")
HAND = cv.imread(str(helpers.ROOT / "segmentation/hand.jpeg"), cv.IMREAD_GRAYSCALE)


def flood_fill(image, seed, threshold):
    """OpenCV's region growing with a fixed range around the seed value."""
    mask = np.zeros((image.shape[0] + 2, image.shape[1] + 2), np.uint8)
    flags = 4 | (255 << 8) | cv.FLOODFILL_FIXED_RANGE | cv.FLOODFILL_MASK_ONLY
    cv.floodFill(image.copy(), mask, (seed[1], seed[0]), 0,
                 threshold - 1, threshold - 1, flags)
    return mask[1:-1, 1:-1]


class SegmentationTest(unittest.TestCase):

    def test_much_darker_pixels_are_rejected(self):
        # 10 - 200 wraps to 66 in uint8, which would pass the threshold of 70.
        image = np.array([[200, 10, 200]], np.uint8)
        result = segmentation.region_growing(image, (0, 0), 70, 100)
        np.testing.assert_array_equal(result, [[255, 0, 0]])

    def test_region_growing_matches_opencv(self):
        for seed in ((160, 250), (150, 400)):
            with self.subTest(seed=seed):
                result = segmentation.region_growing(HAND, seed, 70, 100000)
                np.testing.assert_array_equal(result, flood_fill(HAND, seed, 70))

    def test_click_shows_mask_closing_and_skeleton(self):
        with helpers.headless_gui() as gui:
            def click(_delay):
                on_mouse = gui["setMouseCallback"].call_args.args[1]
                on_mouse(cv.EVENT_LBUTTONDOWN, 250, 160, 0, None)

            gui["waitKey"].side_effect = click
            helpers.run_script("segmentation/segmentation.py")
        shown = helpers.shown_images(gui)
        np.testing.assert_array_equal(shown["Segmented Image"], flood_fill(HAND, (160, 250), 70))
        self.assertTrue(shown["Closed Image"].any())
        self.assertTrue(shown["Skeletonized Image"].any())

    def test_missing_image_is_an_error(self):
        self.assertEqual(helpers.exit_code_without_inputs("segmentation/segmentation.py"), 1)


if __name__ == "__main__":
    unittest.main()
