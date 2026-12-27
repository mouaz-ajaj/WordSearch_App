import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ar_wordsearch.cells import build_cell_map
from ar_wordsearch.perspective import warp_from_corners
from ar_wordsearch.video import run_live, warp_preview
from tests.test_dimensions import detect_and_count, sample


class CellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = sample(10, 12)
        cls.result, cls.layout = detect_and_count(cls.frame)
        cls.cells = build_cell_map(cls.result, cls.layout)

    def test_rectangular_coordinates_and_slices(self):
        self.assertEqual(len(self.cells), 120)
        self.assertEqual(self.cells[5, 6].grid_center, (259.5, 219.5))
        self.assertEqual(self.cells[9, 11].bounds, (440, 360, 480, 400))
        coverage = np.zeros((400, 480), np.uint8)
        for cell in self.cells.values():
            x, y, x1, y1 = cell.bounds
            coverage[y:y1, x:x1] += 1
            self.assertEqual((x1 - x, y1 - y), (40, 40))
        self.assertTrue(np.all(coverage == 1))

    def test_eight_directions(self):
        self.assertEqual(self.cells[5, 6].neighbors, {
            "N": (4, 6), "NE": (4, 7), "E": (5, 7), "SE": (6, 7),
            "S": (6, 6), "SW": (6, 5), "W": (5, 5), "NW": (4, 5)})

    def test_borders_do_not_wrap(self):
        self.assertEqual(self.cells[0, 0].neighbors, {"E": (0, 1), "SE": (1, 1), "S": (1, 0)})
        for (r, c), cell in self.cells.items():
            count = (2 if r in (0, 9) else 3) * (2 if c in (0, 11) else 3) - 1
            self.assertEqual(len(cell.neighbors), count)
            for key in cell.neighbors.values():
                self.assertIn((r, c), self.cells[key].neighbors.values())

    def test_known_input_and_perspective(self):
        corners = np.float32([[100, 80], [579, 80], [579, 479], [100, 479]])
        result = warp_from_corners(self.frame, corners, self.layout.size)
        cells = build_cell_map(result, self.layout)
        np.testing.assert_allclose(cells[5, 6].image_center, (359.5, 299.5))
        corners[1] = (620, 115)
        result = warp_from_corners(self.frame, corners, self.layout.size)
        cells = build_cell_map(result, self.layout)
        points = np.array([cell.image_center for cell in cells.values()])
        actual = cv.perspectiveTransform(points[None], result.H)[0]
        expected = np.array([cell.grid_center for cell in cells.values()])
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_no_map_without_final_grid(self):
        self.assertEqual(build_cell_map(None, None), {})
        self.assertEqual(build_cell_map(self.result, None), {})
        initial = warp_from_corners(self.frame, self.result.corners, (640, 640))
        with self.assertRaises(ValueError):
            build_cell_map(initial, self.layout)

    def test_mirror_only_affects_input_preview(self):
        original = self.frame.copy()
        clean = self.result.warped.copy()
        views = [warp_preview(self.frame, self.result, m, self.layout, self.cells, (0, 0))
                 for m in (False, True)]
        np.testing.assert_array_equal(views[0][:, 760:], views[1][:, 760:])
        self.assertFalse(np.array_equal(views[0][:, :760], views[1][:, :760]))
        np.testing.assert_array_equal(self.frame, original)
        np.testing.assert_array_equal(self.result.warped, clean)

    def test_paused_navigation_export_and_grid_loss(self):
        keys = list(map(ord, " j88888444444462me  eq"))
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.VideoSource") as source, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=keys), \
             patch("ar_wordsearch.video.warp_preview", wraps=warp_preview) as preview:
            source.return_value.read.side_effect = [(True, self.frame), (True, np.zeros_like(self.frame))]
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                run_live()
                selections = [call.args[-1] for call in preview.call_args_list]
                self.assertIn((0, 0), selections)
                self.assertIn((1, 1), selections)
                self.assertIsNone(selections[-1])
                exports = list(Path("warps").glob("*.json"))
                self.assertEqual(len(exports), 1)
                data = json.loads(exports[0].read_text())
                self.assertEqual(len(data["cells"]), 120)
                self.assertEqual(data["cells"][0]["neighbors"]["SE"], [1, 1])
                np.testing.assert_allclose(data["cells"][0]["image_center"], self.cells[0, 0].image_center)
                np.testing.assert_array_equal(cv.imread(str(exports[0].with_suffix(".png"))),
                                              self.result.warped)
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
