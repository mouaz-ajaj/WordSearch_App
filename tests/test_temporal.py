"""Temporal votes, motion rejection and grid identity on a 720p sequence."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ar_wordsearch import live
from ar_wordsearch.live import LOCK_FRAMES, LiveSession, State, live_preview
from ar_wordsearch.reader import Candidate, Reading, UNKNOWN
from ar_wordsearch.solver import Orientation
from ar_wordsearch.temporal import vote_cell, vote_views
from tests.test_live import READY, WORDS, example_frame, step


def mark(letter, score=0.8):
    return Reading(letter, score, 0.03, True, (Candidate(letter, score), Candidate("Z", score-0.03)))


def shifted_letters(frame):
    # Move the ink two columns cyclically, leaving the frame and margins fixed.
    other = frame.copy()
    for col in range(12):
        dst = 424 + col*36
        src = 424 + ((col-2) % 12)*36
        other[104:528, dst+4:dst+32] = frame[104:528, src+4:src+32]
    return other


class VotingTests(unittest.TestCase):
    def test_majority_ignores_unknown_and_keeps_real_candidates(self):
        a, b = mark("A"), mark("B", 0.99)
        self.assertEqual(vote_cell([a, b, mark("A", 0.7), UNKNOWN, mark("A", 0.9)]), a)
        self.assertEqual(vote_cell([a, a, b, b, UNKNOWN]), UNKNOWN)
        self.assertEqual(vote_cell([a, a, UNKNOWN, UNKNOWN, UNKNOWN]), UNKNOWN)
        self.assertEqual(vote_cell([UNKNOWN]*5), UNKNOWN)

    def test_cell_votes_stay_separate_by_rotation_and_position(self):
        samples = []
        for i in range(5):
            views = []
            for j, letter in enumerate("ABCD"):
                readings = {(0, 0): mark("X" if i == j else letter), (0, 1): mark("E")}
                views.append(Orientation(j*90, 1, 2, readings, {k: k for k in readings}))
            samples.append(views)
        voted = vote_views(samples)
        self.assertEqual([v.readings[0, 0].letter for v in voted], list("ABCD"))
        self.assertTrue(all(v.readings[0, 1].letter == "E" for v in voted))


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = example_frame()
        cls.other = shifted_letters(cls.frame)

    def setUp(self):
        self.session = LiveSession(WORDS)

    def advance(self, count, frame=None):
        for _ in range(count):
            step(self.session, self.frame if frame is None else frame)

    def test_motion_blur_never_votes_and_good_votes_survive_a_blurred_frame(self):
        s = self.session
        kernel = np.ones((1, 11), np.float32)/11
        with patch.object(live, "read_orientations", wraps=live.read_orientations) as read:
            self.advance(READY, cv.filter2D(self.frame, -1, kernel))
            self.assertEqual(read.call_count, 0)
            self.advance(LOCK_FRAMES + 1)
            self.assertEqual(len(s.samples), 1)
            self.assertEqual(step(s, cv.filter2D(self.frame, -1, kernel.T)), State.READ)
            self.assertEqual((len(s.samples), read.call_count), (1, 1))
            self.assertEqual(step(s, self.frame), State.READ)
            self.assertEqual((len(s.samples), read.call_count), (2, 2))

    def test_small_shift_keeps_votes_and_new_sheet_drops_them(self):
        s = self.session
        self.advance(LOCK_FRAMES+1)
        self.assertEqual(step(s, np.roll(self.frame, 2, axis=1)), State.READ)
        self.assertEqual(len(s.samples), 2)
        self.assertEqual(step(s, self.other), State.LOST)
        self.assertEqual((len(s.samples), s.searches), (0, 0))

    def test_hand_jitter_during_lock_voting_and_tracking(self):
        s = self.session
        for i in range(32):
            matrix = cv.getRotationMatrix2D((640, 315), 0.65*np.sin(i*1.2), 1+0.003*np.sin(i*0.34))
            matrix[:, 2] += [5*np.sin(i*0.81), 4*np.sin(i*1.27)]
            frame = cv.warpAffine(self.frame, matrix, (1280, 720), borderValue=(180,)*3)
            step(s, frame)
            if i >= READY-1:
                self.assertEqual(s.state, State.TRACK, s.note)
        self.assertEqual((s.detections, s.searches), (1, 1))
        self.assertEqual([r.status for r in s.solution.results], ["exact"]*9)

    def test_slow_worker_does_not_block_tracking_or_publish_after_replacement(self):
        started, release = Event(), Event()

        def blocked_reader(result, layout):
            started.set()
            release.wait(timeout=10)
            return None

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(live, "read_sample", blocked_reader):
            s = self.session = LiveSession(WORDS, executor=pool)
            try:
                self.advance(READY+4)
                self.assertTrue(started.wait(timeout=2))
                self.assertEqual((len(s.pending), len(s.samples)), (5, 0))
                first, *queued = s.pending
                self.assertFalse(first.done())
                previous = s.result.corners.copy()
                self.assertEqual(step(s, np.roll(self.frame, 4, axis=1)), State.READ)
                np.testing.assert_allclose(s.result.corners, previous+[4, 0], atol=1)
                self.assertEqual(step(s, self.other), State.LOST)
                self.assertTrue(all(job.cancelled() for job in queued))
            finally:
                release.set()
            first.result(timeout=2)
            self.advance(3, self.other)
            self.assertEqual((s.state, s.searches, len(s.pending)), (State.LOCK, 0, 0))

    def test_one_wrong_letter_is_outvoted_before_search(self):
        s = self.session
        self.advance(LOCK_FRAMES)
        bad = self.frame.copy()
        # Replace F in FOCUS with O in just the first ballot.
        bad[428:456, 464:492] = self.frame[428:456, 500:528]
        self.assertEqual(step(s, bad), State.READ)
        self.assertEqual(s.samples[0][0].readings[9, 1].letter, "O")
        with patch.object(cv, "putText", wraps=cv.putText) as text:
            live_preview(bad, s, 30, paused=True)
        self.assertTrue(any("Voting   1 / 5" in call.args[1] for call in text.call_args_list))
        self.advance(3)
        self.assertIsNone(s.solution)
        self.assertEqual(step(s, self.frame), State.TRACK)
        self.assertEqual(s.solution.view.readings[9, 1].letter, "F")
        self.assertEqual([r.status for r in s.solution.results], ["exact"]*9)
        self.assertEqual(s.searches, 1)

    def test_same_size_replacement_hides_old_answer_and_updates_paths(self):
        s = self.session
        self.advance(READY)
        self.assertEqual(s.solution.results[1].matches[0].start, (9, 1))
        self.assertEqual(step(s, self.other), State.LOST)
        self.assertIsNone(s.solution)
        self.advance(READY, self.other)
        self.assertIsNone(s.solution)
        self.assertEqual(step(s, self.other), State.TRACK)
        self.assertEqual((s.layout.rows, s.layout.cols), (12, 12))
        self.assertEqual(s.solution.results[1].matches[0].start, (9, 3))
        self.assertEqual(s.searches, 2)


if __name__ == "__main__":
    unittest.main()
