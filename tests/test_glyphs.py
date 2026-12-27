"""T3.1 tests, independent of real photos and the live camera."""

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
from ar_wordsearch.glyphs import components, extract_glyphs, glyph_arrays, isolate, normalize
from ar_wordsearch.video import run_live, warp_screen
from tests.test_dimensions import sample, detect_and_count


class GlyphTests(unittest.TestCase):
    def test_diagonal_connection_without_edge_wrap(self):
        mask = np.zeros((9, 9), np.uint8)
        mask[0, 6:9] = 255
        mask[1, 0] = mask[2, 1] = mask[3, 2] = 255
        self.assertEqual(sorted(len(x) for _, x in components(mask)), [3, 3])

    def test_centering_thin_character_and_translation(self):
        for x in (9, 17, 25):
            mask = np.zeros((40, 40), np.uint8)
            mask[7:27, x:x+5] = 255
            result = normalize(mask)
            ys, xs = np.nonzero(result)
            self.assertEqual((np.ptp(xs)+1, np.ptp(ys)+1), (6, 24))
            self.assertEqual((xs.mean(), ys.mean()), (15.5, 15.5))

    def test_border_noise_and_hole(self):
        frame = np.full((40, 40), 230, np.uint8)
        cv.rectangle(frame, (0, 0), (39, 39), 0, 3)
        cv.circle(frame, (20, 20), 9, 0, 2)
        cv.circle(frame, (6, 7), 1, 0, -1)
        out = isolate(frame)
        self.assertTrue(out.valid)
        self.assertEqual(out.normalized[16, 16], 0)
        self.assertGreater(cv.countNonZero(out.normalized), 0)
        self.assertFalse(out.component[:9, :9].any())
        self.assertFalse(out.component[:, :4].any())

    def test_missing_mark_does_not_invent_letters(self):
        for value in [0, 130, 255]:
            out = isolate(np.full((40, 40), value, np.uint8))
            self.assertFalse(out.valid)
            self.assertFalse(out.normalized.any())
        frame = np.full((40, 40), 235, np.uint8)
        frame[5:7, :] = 10
        self.assertFalse(isolate(frame).valid)
        self.assertEqual(extract_glyphs(None, {}), {})

    def test_uppercase_shapes_at_two_stroke_widths(self):
        for font in [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX,
                     cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX]:
            for thickness in (1, 2):
                for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    with self.subTest(font=font, stroke=thickness, letter=char):
                        image = np.full((40, 40), 245, np.uint8)
                        (w, h), _ = cv.getTextSize(char, font, 0.82, thickness)
                        cv.putText(image, char, ((40-w)//2, (40+h)//2), font,
                                   0.82, 15, thickness, cv.LINE_AA)
                        result = isolate(image)
                        self.assertTrue(result.valid)
                        self.assertEqual(result.normalized.shape, (32, 32))
                        self.assertEqual(set(np.unique(result.normalized)), {0, 255})

    def test_rectangular_map_preserves_invalid_slot_and_clean_input(self):
        result, layout = detect_and_count(sample(9, 13, ruled=True))
        cells = build_cell_map(result, layout)
        x, y, x1, y1 = cells[3, 11].bounds
        result.warped[y:y1, x:x1] = 255
        clean = result.warped.copy()
        glyphs = extract_glyphs(result.warped, cells)
        tiles, valid = glyph_arrays(glyphs, layout)
        self.assertEqual(tiles.shape, (9, 13, 32, 32))
        self.assertFalse(valid[3, 11])
        self.assertTrue(valid[3, 10])
        self.assertFalse(tiles[3, 11].any())
        self.assertEqual(set(glyphs), set(cells))
        np.testing.assert_array_equal(clean, result.warped)

    def test_f_inspects_displayed_frame_once_and_space_clears_results(self):
        frame = sample(10, 12)
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.extract_glyphs", wraps=extract_glyphs) as extract, \
             patch("ar_wordsearch.video.warp_screen", wraps=warp_screen) as screen, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, "f62e eq"))):
            source.return_value.read.side_effect = [(True, frame), (True, np.zeros_like(frame)),
                                                     (True, np.zeros_like(frame))]
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                run_live()
                extract.assert_called_once()
                self.assertEqual(screen.call_args_list[2].args[10], (5, 7))
                self.assertIsNone(screen.call_args.args[-1])
                exports = list(Path("warps").glob("*.npz"))
                self.assertEqual(len(exports), 1)
                with np.load(exports[0]) as data:
                    self.assertEqual(data["glyphs"].shape, (10, 12, 32, 32))
                    self.assertEqual(data["glyph_valid"].dtype, bool)
                    self.assertTrue(data["glyph_valid"].all())
            finally:
                os.chdir(cwd)

    def test_waits_for_grid_after_empty_frame(self):
        frame = sample(10, 12)
        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.extract_glyphs", wraps=extract_glyphs) as extract, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=[ord("f"), -1, ord("8"), ord("q")]):
            source.return_value.read.side_effect = [(True, np.zeros_like(frame)), (True, frame)]
            run_live()
            self.assertEqual(source.return_value.read.call_count, 2)
            self.assertEqual(len(extract.call_args_list), 2)


if __name__ == "__main__":
    unittest.main()
