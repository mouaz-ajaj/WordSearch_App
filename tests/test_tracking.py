"""Tracking tests use known camera transforms, not a second grid detection."""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ar_wordsearch.live import LiveSession, State, live_preview
from ar_wordsearch.tracking import estimate_pose, MIN_INLIERS
from tests.test_live import example_frame, step, READY, WORDS


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = example_frame()

    def lock(self):
        session = LiveSession(WORDS)
        for _ in range(READY):
            step(session, self.frame)
        self.assertEqual(session.state, State.TRACK)
        return session

    def test_motion_preserves_solution_and_updates_camera_geometry(self):
        s = self.lock()
        solution = s.solution
        original = s.result.corners.copy()
        center = tuple(map(float, original.mean(axis=0)))
        for angle, zoom, dx, dy, tilt in [(0, 1, 86, 45, 0), (16, 0.9, 25, 12, 10),
                                          (90, 1, 0, 0, 0), (180, 1, 0, 0, 0),
                                          (0, 1.2, 0, 15, 0), (0, 1, 0, 0, 0)]:
            with self.subTest(angle=angle, zoom=zoom):
                transform = cv.getRotationMatrix2D(center, angle, zoom)
                transform[:, 2] += [dx, dy]
                expected = cv.transform(original[None], transform)[0]
                expected[:, 0] += [tilt, -tilt, tilt, -tilt]
                H = cv.getPerspectiveTransform(original, expected)
                frame = cv.warpPerspective(self.frame, H, (1280, 720), borderValue=(180,)*3)
                self.assertEqual(step(s, frame), State.TRACK, s.note)
                self.assertIs(s.solution, solution)
                self.assertEqual((s.detections, s.reads), (1, 1))
                self.assertGreaterEqual(len(s.pose.points), MIN_INLIERS)
                self.assertLess(np.linalg.norm(s.result.corners - expected, axis=1).max(), 4)
                np.testing.assert_allclose(s.result.H_inv @ s.result.H, np.eye(3), atol=1e-7)
                np.testing.assert_array_equal(s.result.warped, cv.warpPerspective(frame, s.result.H, s.layout.size))

    def test_failed_pose_clears_cache_and_redetects(self):
        s = self.lock()
        with patch.object(s.tracker, "update", return_value=(None, "High reprojection error")):
            self.assertEqual(step(s, self.frame), State.LOST)
        self.assertIsNone(s.solution)
        self.assertIsNone(s.pose)
        self.assertIsNone(s.tracker)
        self.assertEqual(step(s, self.frame), State.SEARCH)
        self.assertEqual(step(s, self.frame), State.LOCK)
        self.assertEqual(s.detections, 2)

    def test_invalid_support_outliers_and_reprojection_error(self):
        corners = np.float32([[30, 30], [450, 30], [450, 450], [30, 450]])
        points = np.float32([(x, y) for x in range(60, 450, 60) for y in range(60, 450, 60)])
        shape = self.frame.shape
        self.assertIsNone(estimate_pose(points[:5], points[:5], corners, shape)[0])
        cluster = points * 0.1 + 100
        self.assertIn("concentrated", estimate_pose(cluster, cluster, corners, shape)[1])
        bad = points.copy()
        bad[::2, 0] += 5
        with patch.object(cv, "findHomography", return_value=(np.eye(3), np.ones((len(points), 1)))):
            self.assertIn("reprojection", estimate_pose(points, bad, corners, shape)[1])
        # A minority of incorrect matches must not drag the grid off target.
        target = points + np.float32([24, 9])
        target[::4] = target[::4][::-1]
        pose, reason = estimate_pose(points, target, corners, shape)
        self.assertIsNone(reason)
        self.assertLess(len(pose.points), len(points))
        np.testing.assert_allclose(pose.corners, corners + [24, 9], atol=0.1)
        # A good geometric fit cannot make an off-camera corner observable.
        clipped, reason = estimate_pose(points, points + np.float32([0, 300]), corners, shape)
        self.assertIsNone(clipped)
        self.assertIn("clipped", reason)

    def test_debug_points_are_preview_only(self):
        s = self.lock()
        step(s, self.frame)
        clean = self.frame.copy()
        normal = live_preview(self.frame, s, 30)
        s.show_points = True
        debug = live_preview(self.frame, s, 30)
        self.assertFalse(np.array_equal(normal, debug))
        np.testing.assert_array_equal(clean, self.frame)
        np.testing.assert_array_equal(normal[:, 920:], debug[:, 920:])


if __name__ == "__main__":
    unittest.main()
