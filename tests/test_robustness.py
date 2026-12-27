"""T4.4 tests use independent camera geometry and annotated letters."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ar_wordsearch.live import LiveSession, State, live_preview
from ar_wordsearch.perspective import cell_span
from ar_wordsearch.search import load_words
from T3_4.measure import reference_paths
from T4_4.measure import APP, PRINT, WORDS, acquire, assess, noisy_frame, project, render
from tests.test_live import step


class GeometryTests(unittest.TestCase):
    def test_rectangular_grid_is_measured_before_the_square_cell_warp(self):
        corners = np.float32([[30, 25], [310, 25], [310, 255], [30, 255]])
        np.testing.assert_allclose(cell_span(corners, 10, 14), (20, 23), atol=0.001)
        for angle in (0, 29, 45, 90, 181, 345):
            np.testing.assert_allclose(cell_span(project(roll=angle), 12, 12), (36, 36), atol=0.001)

    def test_tilt_foreshortens_cells_and_is_symmetric_in_direction(self):
        low, high = cell_span(project(yaw=50), 12, 12)
        self.assertLess(low, 18)
        self.assertGreater(high, 36)
        np.testing.assert_allclose(cell_span(project(pitch=-50), 12, 12), (low, high), atol=0.001)


class RobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.ocl.setUseOpenCL(False)
        cls.sheet = cv.imdecode(np.fromfile(PRINT / "example_3.png", np.uint8), cv.IMREAD_GRAYSCALE)
        blocks = (APP / "T3_2/reference_grids.txt").read_text(encoding="ascii").strip().split("\n\n")
        cls.ref = np.array([list(line) for line in blocks[2].splitlines()])
        cls.truth = reference_paths(cls.ref, load_words(WORDS))

    def test_fresh_rotated_read_is_verified_against_original_paths(self):
        corners = project(roll=105)
        session = acquire(render(self.sheet, corners))
        row = assess(session, corners, self.ref, self.truth)
        self.assertEqual((row["all_paths"], row["exact_paths"], row["false_paths"]), (1, 9, 0))
        self.assertNotEqual(row["correction_cw"], 0)
        # A correct string on the wrong physical side must not count as a hit.
        wrong = assess(session, np.roll(corners, 1, axis=0), self.ref, self.truth)
        self.assertEqual((wrong["angle_ok"], wrong["all_paths"]), (0, 0))

    def test_track_a_progressive_tilt_without_reading_again(self):
        session = acquire(render(self.sheet, project()))
        self.assertEqual(session.state, State.TRACK)
        start = session.result.corners.copy()
        rng = np.random.default_rng(43)
        for angle in range(2, 55, 2):
            corners = project(pitch=angle)
            frame = noisy_frame(render(self.sheet, corners), rng)
            self.assertEqual(step(session, frame), State.TRACK, (angle, session.note))
            transform = cv.getPerspectiveTransform(project(), corners)
            expected = cv.perspectiveTransform(start[None], transform)[0]
            self.assertLess(np.linalg.norm(session.result.corners-expected, axis=1).max(), 4)
        self.assertEqual((session.detections, session.reads, session.searches), (1, 1, 1))

    def test_live_preview_offers_distance_hint_without_rejecting_small_grid(self):
        session = LiveSession(WORDS)
        frame = noisy_frame(render(self.sheet, project(cell=20)), np.random.default_rng(42))
        self.assertEqual(step(session, frame), State.LOCK)
        with patch.object(cv, "putText", wraps=cv.putText) as text:
            live_preview(frame, session, 30)
        labels = [call.args[1] for call in text.call_args_list]
        self.assertTrue(any(label.startswith("Smallest cell side") for label in labels))
        self.assertTrue(any("Move closer" in label for label in labels))


if __name__ == "__main__":
    unittest.main()
