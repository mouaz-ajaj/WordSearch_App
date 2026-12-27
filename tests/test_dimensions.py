"""T2.3. Counts are used to make the test images, not passed to detection."""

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

from ar_wordsearch.dimensions import CELL_PX, best_count, count_dimensions, fit_grid
from ar_wordsearch.grid import find_grid_frame
from ar_wordsearch.perspective import rectify_grid
from ar_wordsearch.video import detection_copy, run_live, warp_preview
from tests.test_grid import page


def sample(rows, cols, ruled=False):
    frame = page(rows, cols)
    if ruled:
        for j in range(1, cols):
            x = 400 + round(480*j/cols)
            cv.line(frame, (x, 125), (x, 605), (0, 0, 0), 2)
        for i in range(1, rows):
            y = 125 + round(480*i/rows)
            cv.line(frame, (400, y), (880, y), (0, 0, 0), 2)
    return frame


def detect_and_count(frame):
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    return fit_grid(frame, rectify_grid(frame, quad))


class DimensionTests(unittest.TestCase):
    def test_all_sizes_with_and_without_printed_lines(self):
        for ruled in (False, True):
            for rows in range(8, 17):
                for cols in range(8, 17):
                    with self.subTest(rows=rows, cols=cols, ruled=ruled):
                        result, layout = detect_and_count(sample(rows, cols, ruled))
                        self.assertIsNotNone(layout)
                        self.assertEqual((layout.rows, layout.cols), (rows, cols))
                        self.assertEqual(result.warped.shape[:2], (rows * CELL_PX, cols * CELL_PX))

    def test_perspective_and_final_transforms(self):
        for rows, cols in [(8, 16), (9, 13), (16, 8), (11, 15)]:
            for ruled in (False, True):
                frame = sample(rows, cols, ruled)
                w, h = cols*30, rows*30
                src = np.float32([[400, 125], [880, 125], [880, 605], [400, 605]])
                dst = np.float32([[420, 110], [420+w, 165], [454+w, 135+h], [365, 110+h]])
                im = cv.warpPerspective(frame, cv.getPerspectiveTransform(src, dst),
                                        (1280, 720), borderValue=(140, 140, 140))
                result, layout = detect_and_count(im)
                self.assertEqual((layout.rows, layout.cols), (rows, cols))
                w, h = layout.size
                mapped = cv.perspectiveTransform(result.corners[None], result.H)[0]
                np.testing.assert_allclose(mapped, [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], atol=1e-3)
                np.testing.assert_allclose(result.H_inv @ result.H, np.eye(3), atol=1e-8)
                np.testing.assert_array_equal(result.warped, cv.warpPerspective(im, result.H, layout.size))

    def test_rotation_swaps_axes(self):
        board = sample(9, 13)[125:605, 400:880]
        for i in range(4):
            layout = count_dimensions(np.rot90(board, i).copy())
            expected = (13, 9) if i % 2 else (9, 13)
            self.assertEqual((layout.rows, layout.cols), expected)

    def test_weak_or_missing_evidence_does_not_guess(self):
        self.assertEqual(fit_grid(None, None), (None, None))
        self.assertIsNone(best_count(np.zeros(9)))
        self.assertIsNone(best_count(np.array([0.5, 0.49] + [0]*7)))
        self.assertIsNone(count_dimensions(np.full((640, 640), 255, np.uint8)))
        self.assertIsNone(count_dimensions(page(kind="lines")[125:605, 400:880]))

    def test_overlay_stays_out_of_original_and_final_image(self):
        frame = sample(12, 9)
        original = frame.copy()
        result, layout = detect_and_count(frame)
        clean = result.warped.copy()
        normal = warp_preview(frame, result, layout=layout)
        mirror = warp_preview(frame, result, True, layout)
        np.testing.assert_array_equal(normal[:, 760:], mirror[:, 760:])
        np.testing.assert_array_equal(result.warped, clean)
        np.testing.assert_array_equal(frame, original)

    def test_pause_toggle_export_and_no_stale_count(self):
        frame = sample(10, 12)
        keys = list(map(ord, " wDme  eq"))
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.VideoSource") as source, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=keys):
            source.return_value.read.side_effect = [(True, frame), (True, np.zeros_like(frame))]
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                run_live()
                self.assertEqual(source.return_value.read.call_count, 2)
                exports = list(Path("warps").glob("*.npz"))
                self.assertEqual(len(exports), 1)
                image = cv.imread(str(exports[0].with_suffix(".png")))
                with np.load(exports[0]) as saved:
                    self.assertEqual((saved["rows"], saved["cols"], saved["cell_px"]), (10, 12, 40))
                    self.assertEqual(image.shape[:2], (400, 480))
                    np.testing.assert_array_equal(image, cv.warpPerspective(frame, saved["H"], (480, 400)))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
