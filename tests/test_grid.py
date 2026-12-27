"""Synthetic T2.1 cases, independent of the team's camera photos."""

import os
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

from ar_wordsearch.grid import convex_quad, draw_grid_frame, find_grid_frame
from ar_wordsearch.video import detection_copy, run_live


def page(rows=10, cols=10, angle=0, kind="letters"):
    frame = np.full((720, 1280, 3), 220, np.uint8)
    cv.rectangle(frame, (300, 42), (980, 678), (255, 255, 255), -1)
    cv.rectangle(frame, (300, 42), (980, 678), (0, 0, 0), 4)  # Larger paper outline
    cv.rectangle(frame, (400, 125), (880, 605), (0, 0, 0), 5)
    for r in range(rows):
        if kind == "text":
            text = "Here is ordinary text for a test."[:20 + r % 7]
            cv.putText(frame, text, (420, 155 + int(440*r/rows)), 0, 0.85, (0, 0, 0), 2, cv.LINE_AA)
            continue
        for c in range(cols):
            if kind == "lines":
                cv.rectangle(frame, (400 + round(480*c/cols), 125 + round(480*r/rows)),
                             (400 + round(480*(c+1)/cols), 125 + round(480*(r+1)/rows)), (0, 0, 0), 2)
            if kind == "letters":
                x = 400 + int(480*(c+0.5)/cols)
                y = 125 + int(480*(r+0.5)/rows)
                ch = chr(65 + (r*17+c) % 26)
                scale = 10/max(rows, cols)
                (w, h), _ = cv.getTextSize(ch, 0, scale, 2)
                cv.putText(frame, ch, (x-w//2, y+h//2), 0, scale, (0, 0, 0), 2, cv.LINE_AA)
    rotation = cv.getRotationMatrix2D((640, 365), angle, 1)
    return cv.warpAffine(frame, rotation, (1280, 720), borderValue=(200, 200, 200))


def detect(frame):
    return find_grid_frame(detection_copy(frame), frame.shape)[0]


class GridTests(unittest.TestCase):
    def test_grid_beats_larger_paper_and_scales_back(self):
        frame = page()
        quad = detect(frame)
        self.assertIsNotNone(quad)
        self.assertEqual(quad.shape, (4, 2))
        for point in [(400, 125), (880, 125), (880, 605), (400, 605)]:
            self.assertLess(np.linalg.norm(quad - point, axis=1).min(), 9)

    def test_unknown_counts_and_rotation(self):
        for rows, cols, angle in [(8, 8, 30), (12, 14, 45), (16, 16, 135)]:
            with self.subTest(rows=rows, cols=cols, angle=angle):
                quad = detect(page(rows, cols, angle))
                self.assertIsNotNone(quad)
                self.assertAlmostEqual(cv.contourArea(quad) / (480*480), 1, delta=0.08)

    def test_negative_frames(self):
        self.assertIsNone(detect(np.zeros((720, 1280, 3), np.uint8)))
        for kind in ("blank", "lines", "text"):
            with self.subTest(kind=kind):
                self.assertIsNone(detect(page(kind=kind)))

    def test_degenerate_contour(self):
        self.assertIsNone(convex_quad(np.int32([[20, 50], [90, 50], [180, 50], [220, 50]])))

    def test_no_previous_quad_or_dirty_frame(self):
        frame = page()
        before = frame.copy()
        marked = draw_grid_frame(frame, detect(frame))
        self.assertFalse(np.array_equal(marked, before))
        np.testing.assert_array_equal(frame, before)
        empty = np.full_like(frame, 255)
        np.testing.assert_array_equal(draw_grid_frame(empty, detect(empty)), empty)

    def test_g_while_paused_keeps_snapshot_clean(self):
        frame = page()
        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.save_snapshot", return_value="raw.png") as save, \
             patch("ar_wordsearch.video.find_grid_frame", wraps=find_grid_frame) as detector, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, " Gsmgq"))):
            source.return_value.read.return_value = True, frame
            run_live()
            source.return_value.read.assert_called_once()
            detector.assert_called_once()
            self.assertEqual(detector.call_args.args[0].shape, (360, 640, 3))
            self.assertIs(save.call_args.args[0], frame)


if __name__ == "__main__":
    unittest.main()
