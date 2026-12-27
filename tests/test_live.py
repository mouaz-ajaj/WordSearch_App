"""T4.1 state transitions with real T2/T3 and a simulated video source."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch import live, video
from ar_wordsearch.live import LOCK_FRAMES, VOTE_FRAMES, LiveSession, State, live_preview


EXAMPLE = APP / "Print_Tests" / "example_3"
WORDS = EXAMPLE / "words.txt"
READY = LOCK_FRAMES + VOTE_FRAMES


def example_frame():
    png = np.fromfile(EXAMPLE / "example_3.png", dtype=np.uint8)
    image = cv.imdecode(png, cv.IMREAD_COLOR)
    frame = np.full((720, 1280, 3), 180, np.uint8)
    frame[:, 385:895] = cv.resize(image, (510, 720), interpolation=cv.INTER_AREA)
    return frame


def step(session, frame):
    session.step(frame, video.detection_copy(frame))
    return session.state


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = example_frame()
        cls.blank = np.full_like(cls.frame, 180)

    def test_stationary_scene_solves_once_without_freezing(self):
        session = LiveSession(WORDS)
        with patch.object(live, "find_grid_frame", wraps=live.find_grid_frame) as detect, \
             patch.object(live, "read_orientations", wraps=live.read_orientations) as read, \
             patch.object(live, "solve", wraps=live.solve) as solve:
            states = [step(session, self.frame) for _ in range(30)]
        self.assertEqual(states[:3], [State.LOCK, State.LOCK, State.READ])
        self.assertEqual(states[LOCK_FRAMES-1:READY-1], [State.READ] * VOTE_FRAMES)
        self.assertEqual(states[READY-1:], [State.TRACK] * (31-READY))
        self.assertEqual((detect.call_count, read.call_count, solve.call_count), (1, VOTE_FRAMES, 1))
        self.assertEqual(session.detection_rate, 1/30)
        self.assertEqual([r.status for r in session.solution.results], ["exact"] * 9)
        self.assertEqual(step(session, cv.convertScaleAbs(self.frame, alpha=0.85, beta=8)), State.TRACK)

    def test_lost_clears_results_and_restarts(self):
        session = LiveSession(WORDS)
        self.assertEqual(step(session, self.blank), State.SEARCH)
        for _ in range(READY):
            step(session, self.frame)
        self.assertIsNotNone(session.solution)
        self.assertEqual(step(session, self.blank), State.LOST)
        self.assertEqual(session.stable, 0)
        for value in (session.solution, session.result, session.reference, session.layout):
            self.assertIsNone(value)
        self.assertEqual(step(session, self.blank), State.SEARCH)
        for _ in range(READY):
            step(session, self.frame)
        self.assertEqual(session.state, State.TRACK)
        self.assertEqual(session.reads, 2)
        self.assertEqual(session.searches, 1)

    def test_fast_motion_pauses_lock_and_loss_clears_it(self):
        shifted = np.roll(self.frame, 70, axis=1)
        session = LiveSession(WORDS)
        step(session, self.frame)
        self.assertEqual(step(session, shifted), State.LOCK)
        self.assertEqual((session.stable, session.detections), (0, 1))
        for count, next_frame in [(3, self.blank), (3, self.frame[::2])]:
            with self.subTest(count=count, shape=next_frame.shape):
                session = LiveSession(WORDS)
                for _ in range(count):
                    step(session, self.frame)
                self.assertEqual(step(session, next_frame), State.LOST)
                self.assertEqual(session.reads, 0)
                self.assertIsNone(session.solution)

    def test_bad_list_and_unreadable_grid_do_not_publish_solution(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "words.txt"
            path.write_text("one", encoding="utf-8")
            bad = LiveSession(path)
            self.assertEqual(step(bad, self.frame), State.SEARCH)
            self.assertEqual(bad.detections, 0)
        session = LiveSession(WORDS)
        for _ in range(3):
            step(session, self.frame)
        with patch.object(live, "extract_glyphs", return_value={}):
            self.assertEqual(step(session, self.frame), State.LOST)
        self.assertIsNone(session.solution)

    def test_preview_uses_live_frame_and_draws_state_without_changing_input(self):
        session = LiveSession(WORDS)
        frame = self.frame.copy()
        step(session, frame)
        with patch.object(cv, "putText", wraps=cv.putText) as text:
            normal = live_preview(frame, session, 30)
        self.assertTrue(any("LOCK" in call.args[1] for call in text.call_args_list))
        flipped = live_preview(frame, session, 30, mirror=True)
        self.assertEqual(normal.shape, (720, 1280, 3))
        np.testing.assert_array_equal(flipped[68:640, 18:898], normal[68:640, 18:898][:, ::-1])
        np.testing.assert_array_equal(frame, self.frame)

    def test_hotkey_pause_reset_and_return_to_manual(self):
        log = []
        def render(frame, session, fps, paused, mirror, message):
            log.append((session.state, session.frames, paused))
            return live_preview(frame, session, fps, paused, mirror, message)

        keys = [ord(c) for c in "y mm  r yq"]
        with patch.object(video, "VideoSource") as source, \
             patch.object(video, "live_preview", side_effect=render), \
             patch.object(cv, "imshow"), patch.object(cv, "setMouseCallback"), \
             patch.object(cv, "destroyAllWindows"), patch.object(cv, "waitKey", side_effect=keys):
            source.return_value.read.return_value = True, self.frame
            video.run_live(words=WORDS)
            source.return_value.release.assert_called_once()
        self.assertEqual([entry[1] for entry in log], [1, 1, 1, 1, 2, 2, 0, 1])
        self.assertEqual(log[6], (State.SEARCH, 0, True))

    def test_states_option_and_list_switch_clear_previous_solution(self):
        other = APP / "Print_Tests" / "example_4" / "words.txt"
        log = []

        def render(frame, session, fps, paused, mirror, message):
            log.append((session.path, session.state, session.solution is not None))
            return live_preview(frame, session, fps, paused, mirror, message)

        def key(_):
            if len(log) > 1200 or log[-1][0] == other:
                return 27
            return 9 if log[-1][1] is State.TRACK else -1

        with patch.object(sys, "argv", ["app", "--states"]), \
             patch.object(video, "word_sources", return_value=[WORDS, other]), \
             patch.object(video, "VideoSource") as source, \
             patch.object(video, "live_preview", side_effect=render), \
             patch.object(cv, "imshow"), patch.object(cv, "setMouseCallback"), \
             patch.object(cv, "destroyAllWindows"), patch.object(cv, "waitKey", side_effect=key):
            source.return_value.read.return_value = True, self.frame
            video.main()
        self.assertEqual(log[-2:], [(WORDS, State.TRACK, True), (other, State.LOCK, False)])


if __name__ == "__main__":
    unittest.main()
