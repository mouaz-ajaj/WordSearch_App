"""T4.5: shadows, partial obstruction and alternative ink masks."""

import sys
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ar_wordsearch.cells import build_cell_map
from ar_wordsearch.lighting import alternate_glyphs, combine
from ar_wordsearch.live import LOCK_FRAMES, LiveSession, State
from ar_wordsearch.reader import Candidate, Reading, UNKNOWN
from ar_wordsearch.video import solve_photo
from T4_5.measure import locked, scene
from tests.test_live import example_frame, step, WORDS


class LightingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.ocl.setUseOpenCL(False)
        cls.frame = example_frame()

    def test_two_masks_produce_one_reading_with_distinct_candidates(self):
        def reading(chars, scores):
            choices = tuple(Candidate(c, p) for c, p in zip(chars, scores))
            return Reading(chars[0], scores[0], scores[0]-scores[1], False, choices)

        old = reading("OQC", (0.82, 0.7, 0.6))
        new = reading("QOG", (0.89, 0.79, 0.72))
        self.assertIs(combine(old, UNKNOWN), old)
        self.assertIs(combine(UNKNOWN, UNKNOWN), UNKNOWN)
        merged = combine(old, new)
        self.assertEqual(merged.letter, "Q")
        self.assertTrue(merged.review)
        self.assertEqual([x.letter for x in merged.candidates], list("QOG"))
        self.assertAlmostEqual(merged.candidates[1].score, 0.82)

    def test_normal_light_fast_path_and_nonuniform_light(self):
        session = LiveSession(WORDS)
        step(session, self.frame)
        cells = build_cell_map(session.result, session.layout)
        self.assertIsNone(alternate_glyphs(session.result.warped, cells))
        frame, _ = scene(self.frame, "shadow", 0)
        warp, solution = solve_photo(frame, session.words, "words.txt")
        self.assertIsNotNone(alternate_glyphs(warp, cells))
        self.assertEqual([r.status for r in solution.results], ["exact"]*9)

    def test_votes_wait_until_cover_is_removed_but_allow_shadows(self):
        s = LiveSession(WORDS)
        for _ in range(LOCK_FRAMES+1):
            step(s, self.frame)
        blocked, _ = scene(self.frame, "edge", 0)
        self.assertEqual(step(s, blocked), State.READ)
        self.assertEqual(len(s.samples), 1)
        self.assertEqual(s.covered.sum(), 36)
        for kind in ("step", "shadow"):
            shadowed, _ = scene(self.frame, kind, 0)
            self.assertEqual(step(s, shadowed), State.READ)
            self.assertFalse(s.covered.any())
        self.assertEqual(len(s.samples), 3)
        self.assertEqual(s.detections, 1)

    def test_tracked_solution_follows_grid_under_occlusion_and_light_changes(self):
        for kind in ("edge", "block", "pen", "shadow", "step"):
            with self.subTest(kind=kind):
                s = locked(self.frame)
                answer = s.solution
                original = s.result.corners.copy()
                for i in (0, 4, 8, 12, 16, 20, 23):
                    frame, transform = scene(self.frame, kind, i)
                    self.assertEqual(step(s, frame), State.TRACK, s.note)
                    target = cv.transform(original[None], transform)[0]
                    self.assertLess(np.linalg.norm(s.result.corners-target, axis=1).max(), 3)
                    self.assertIs(answer, s.solution)
                self.assertEqual(step(s, self.frame), State.TRACK)
                self.assertFalse(s.covered.any())
                self.assertEqual((s.searches, s.detections), (1, 1))

    def test_major_obstruction_is_not_treated_as_a_visible_board(self):
        s = locked(self.frame)
        hidden = self.frame.copy()
        hidden[100:532, 424:785] = 135
        self.assertEqual(step(s, hidden), State.LOST)
        self.assertIsNone(s.solution)
        self.assertIsNone(s.covered)


if __name__ == "__main__":
    unittest.main()
