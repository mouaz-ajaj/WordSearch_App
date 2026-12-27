"""No camera or GUI required for T2.5."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ar_wordsearch.grid import Evidence, MIN_SCORE, find_grid_frame
from ar_wordsearch.video import detection_copy, grid_preview, run_live, warp_screen
from T2_5.cases import cases, columns, dots, paragraph
from tests.test_grid import page


class RejectionTests(unittest.TestCase):
    def test_positive_and_negative_controls(self):
        info = {}
        for name, frame, expected in cases():
            with self.subTest(name=name):
                quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape, info)
                self.assertEqual(quad is not None, expected)
                self.assertEqual(info["reason"] is None, expected)
                if name == "empty":
                    self.assertIsNone(info["coverage"])
                    self.assertIsNone(info["variation"])

    def test_strong_repetition_is_not_enough(self):
        for make, reason in [(columns, "Too many empty or dense cells"), (dots, "Uniform marks")]:
            frame = make()
            info = {}
            quad, score, _ = find_grid_frame(detection_copy(frame), frame.shape, info)
            self.assertGreater(score, MIN_SCORE)
            self.assertIsNone(quad)
            self.assertEqual(info["reason"], reason)

    def test_a_rejected_candidate_cannot_displace_a_grid(self):
        good = np.float32([[10, 10], [10, 90], [90, 90], [90, 10]])
        bad = good + 100
        def evaluate(gray, points):
            return Evidence(None, 0.55) if points is good else Evidence("Uniform marks", 0.92)
        for order in [(good, bad), (bad, good)]:
            with patch("ar_wordsearch.grid.candidates", return_value=order), \
                 patch("ar_wordsearch.grid.evaluate_candidate", side_effect=evaluate):
                frame = page()
                quad, score, _ = find_grid_frame(frame, frame.shape)
                np.testing.assert_array_equal(quad, good)
                self.assertEqual(score, 0.55)

    def test_rejection_reason_and_clean_frame(self):
        frame = paragraph()
        original = frame.copy()
        (view,), details = grid_preview(frame, detection_copy(frame))
        self.assertIn("REJECT", details[0])
        self.assertIn("Weak row or column pattern", details[0])
        np.testing.assert_array_equal(view, original)
        np.testing.assert_array_equal(frame, original)

    def test_grid_loss_and_recovery(self):
        frames = [page(10, 12), paragraph(), dots(), page(12, 14)]
        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.warp_screen", wraps=warp_screen) as render, \
             patch("ar_wordsearch.video.save_warp", return_value="test") as save, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, "eeeq"))):
            source.return_value.read.side_effect = [(True, f) for f in frames]
            run_live(cells=True)
            save.assert_called_once()
            calls = [call.args for call in render.call_args_list]
            self.assertEqual([len(args[9]) for args in calls], [120, 0, 0, 168])
            for args in calls[1:3]:
                self.assertIsNone(args[1])
                self.assertIsNone(args[8])
                self.assertIsNone(args[10])
                self.assertTrue(args[11])
            self.assertEqual(calls[-1][10], (5, 7))
            self.assertIsNone(calls[-1][11])

    def test_ambiguous_count_blocks_export(self):
        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.dimensions.count_dimensions", return_value=None), \
             patch("ar_wordsearch.video.save_warp") as save, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, "eq"))):
            source.return_value.read.return_value = (True, page())
            run_live(dimensions=True)
            save.assert_not_called()

    def test_x_saves_only_a_manually_labeled_clean_frame(self):
        frame = paragraph()
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.__file__", str(Path(folder)/"ar_wordsearch"/"video.py")), \
             patch("ar_wordsearch.video.VideoSource") as source, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, "xg mxq"))):
            source.return_value.read.return_value = (True, frame)
            run_live()
            files = list((Path(folder)/"T2_5"/"negatives").glob("*.png"))
            self.assertEqual(len(files), 1)
            saved = cv.imdecode(np.fromfile(files[0], np.uint8), cv.IMREAD_COLOR)
            np.testing.assert_array_equal(saved, frame)


if __name__ == "__main__":
    unittest.main()
