"""T2.2 checks use generated images and never open the physical camera."""

import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

from ar_wordsearch.perspective import order_corners, refine_corners, rectify_grid
from ar_wordsearch.video import run_live, warp_preview


class PerspectiveTests(unittest.TestCase):
    def setUp(self):
        self.quad = np.float32([[32, 20], [208, 40], [230, 167], [15, 185]])
        self.frame = np.full((208, 256, 3), 233, np.uint8)

    def test_24_orders_and_exact_diamond_ties(self):
        diamond = np.float32([[100, 0], [200, 100], [100, 200], [0, 100]])
        for points in (self.quad, diamond):
            for order in itertools.permutations(range(4)):
                np.testing.assert_array_equal(order_corners(points[list(order)]), points)

    def test_consistent_numbers_over_full_rotation(self):
        square = np.float32([[40, 40], [160, 40], [160, 160], [40, 160]])
        previous = None
        for angle in range(0, 361, 5):
            turn = cv.getRotationMatrix2D((100, 100), angle, 1)
            expected = cv.transform(square[None], turn)[0]
            previous = order_corners(expected[[3, 0, 2, 1]], previous)
            np.testing.assert_allclose(previous, expected, atol=1e-4)

    def test_invalid_input_does_not_warp(self):
        bad_inputs = [None, np.zeros((4, 2)), [[0, 0], [90, 0], [50, 30], [50, 100]],
                      [[10, 10], [20, 20], [30, 30], [40, 40]], self.quad + 1000, self.quad*np.nan]
        for bad in bad_inputs:
            self.assertIsNone(rectify_grid(self.frame, bad))

    def test_subpixel_improves_known_corners(self):
        # Rasterize a fine outline above the working resolution, then sample it.
        expected = np.float32([[28.3, 38.1], [190.2, 26.8], [203.7, 177.2], [18.4, 176.6]])
        high = np.full((224*8, 224*8), 255, np.uint8)
        cv.polylines(high, [np.rint((expected + 0.5)*8 - 0.5).astype(np.int32)], True, 0, 16)
        image = cv.resize(high, (224, 224), interpolation=cv.INTER_AREA)
        image = cv.GaussianBlur(image, (3, 3), 0)
        start = expected + np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
        refined = refine_corners(image, start)
        error = np.linalg.norm(refined - expected, axis=1)
        self.assertLess(error.max(), 1.0)
        self.assertLess(error.mean(), np.linalg.norm(start - expected, axis=1).mean())

    def test_flat_and_border_patches_keep_safe_estimates(self):
        gray = np.zeros((200, 300), np.uint8)
        points = np.float32([[0, 0], [200, 40], [230, 167], [15, 185]])
        np.testing.assert_array_equal(refine_corners(gray, points), points)

    def test_mapping_round_trip_and_no_reflection(self):
        colors = [(0, 0, 230), (40, 200, 0), (220, 0, 0), (20, 70, 90)]
        for point, color in zip(self.quad, colors):
            cv.circle(self.frame, tuple(point.astype(int)), 10, color, -1)
        original = self.frame.copy()
        result = rectify_grid(self.frame, self.quad[[2, 1, 3, 0]], size=(300, 210))
        self.assertEqual(result.warped.shape, (210, 300, 3))
        dst = np.float32([[0, 0], [299, 0], [299, 209], [0, 209]])
        mapped = cv.perspectiveTransform(result.corners[None], result.H)[0]
        np.testing.assert_allclose(mapped, dst, atol=1e-3)
        for (x, y), color in zip(dst.astype(int), colors):
            np.testing.assert_array_equal(result.warped[y, x], color)
        interior = np.float32([[[67, 99], [133, 85], [149, 116]]])
        grid = cv.perspectiveTransform(interior, result.H)
        np.testing.assert_allclose(cv.perspectiveTransform(grid, result.H_inv), interior, atol=1e-3)
        np.testing.assert_array_equal(self.frame, original)

    def test_mirror_only_affects_input(self):
        self.frame[:, :100] = 50
        result = rectify_grid(self.frame, self.quad)
        normal = warp_preview(self.frame, result)
        mirrored = warp_preview(self.frame, result, True)
        np.testing.assert_array_equal(normal[:, 760:], mirrored[:, 760:])
        self.assertFalse(np.array_equal(normal[:, :760], mirrored[:, :760]))

    def test_pause_export_and_loss_do_not_reuse_old_transform(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.find_grid_frame", side_effect=[(self.quad, 0.6, 2), (None, 0, 0)]) as find, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, " wme  eq"))):
            source.return_value.read.return_value = True, self.frame
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                run_live()
                self.assertEqual(find.call_count, 2)
                self.assertEqual(source.return_value.read.call_count, 2)
                saved = list(Path("warps").glob("*.npz"))
                self.assertEqual(len(saved), 1)
                png = cv.imread(str(saved[0].with_suffix(".png")))
                self.assertEqual(png.shape, (640, 640, 3))
                with np.load(saved[0]) as data:
                    np.testing.assert_array_equal(data["corners"], self.quad)
                    np.testing.assert_allclose(data["H"] @ data["H_inv"], np.eye(3), atol=1e-9)
                    np.testing.assert_array_equal(png, cv.warpPerspective(self.frame, data["H"], (640, 640)))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
