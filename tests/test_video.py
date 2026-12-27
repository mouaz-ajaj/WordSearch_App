"""Tests use generated pixels. No physical camera or desktop is required."""

import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

# Running this file directly puts tests/ on the import path instead of its parent.
app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

from ar_wordsearch.video import VideoSource, detection_copy, run_live


class VideoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

    def test_folder_order_and_end(self):
        os.mkdir("images")
        for n in (2, 1):
            frame = np.full((40, 80, 3), n, dtype=np.uint8)
            self.assertTrue(cv.imwrite(f"images/{n}.png", frame))
        with open("images/words.txt", "w") as file:
            file.write("CAMERA")
        source = VideoSource("images")
        for n in (1, 2):
            ok, frame = source.read()
            self.assertTrue(ok)
            self.assertTrue(np.all(frame == n))
        self.assertEqual(source.read(), (False, None))
        source.release()

    def test_missing_inputs(self):
        with self.assertRaises(FileNotFoundError):
            VideoSource("missing.mp4")
        with self.assertRaises(ValueError):
            VideoSource(".")

    def test_downscale_keeps_full_frame(self):
        full = np.full((720, 1280, 3), 175, dtype=np.uint8)
        small = detection_copy(full)
        self.assertEqual(small.shape, (360, 640, 3))
        small[:] = 0
        self.assertTrue(np.all(full == 175))

    def test_paused_snapshot_and_resume(self):
        first = np.full((720, 1280, 3), 96, dtype=np.uint8)
        second = np.zeros_like(first)
        keys = [ord("p"), ord("s"), ord(" "), 27]
        with patch.object(cv, "VideoCapture") as capture, \
             patch.object(cv, "imshow") as show, \
             patch.object(cv, "waitKey", side_effect=keys), \
             patch.object(cv, "destroyAllWindows") as close:
            cap = capture.return_value
            cap.read.side_effect = [(True, first.copy()), (True, second)]
            run_live()
            if os.name == "nt":
                capture.assert_called_once_with(0, cv.CAP_DSHOW)
            else:
                capture.assert_called_once_with(0)
            cap.set.assert_any_call(cv.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set.assert_any_call(cv.CAP_PROP_FRAME_HEIGHT, 720)
            self.assertEqual(show.call_count, 4)
            self.assertEqual(cap.read.call_count, 2)
            cap.release.assert_called_once()
            close.assert_called_once()
        snapshots = os.listdir("snapshots")
        self.assertEqual(len(snapshots), 1)
        saved = cv.imread(os.path.join("snapshots", snapshots[0]))
        np.testing.assert_array_equal(saved, first)

    def test_mirror_toggle_leaves_snapshot_and_text_readable(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[130:200, 20:60] = (10, 100, 250)
        original = frame.copy()
        keys = [ord("p"), ord("m"), ord("s"), ord("M"), 27]
        with patch.object(cv, "VideoCapture") as capture, \
             patch.object(cv, "imshow") as show, \
             patch.object(cv, "waitKey", side_effect=keys), \
             patch.object(cv, "destroyAllWindows"):
            capture.return_value.read.return_value = True, frame
            run_live(0, mirror=False)
            capture.return_value.read.assert_called_once()
        normal, mirrored, restored = [show.call_args_list[i].args[1] for i in (1, 2, 4)]
        np.testing.assert_array_equal(mirrored[100:], original[100:, ::-1])
        np.testing.assert_array_equal(restored[100:], original[100:])
        np.testing.assert_array_equal(normal[:24], mirrored[:24])
        np.testing.assert_array_equal(frame, original)
        saved = cv.imread(os.path.join("snapshots", os.listdir("snapshots")[0]))
        np.testing.assert_array_equal(saved, original)

    def test_both_launch_modes(self):
        for args in (["-m", "ar_wordsearch"], [os.path.join("ar_wordsearch", "__main__.py")]):
            result = subprocess.run([sys.executable, *args, "--help"], cwd=app_dir,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--source", result.stdout)
            self.assertIn("--mirror", result.stdout)

    def test_camera_unavailable(self):
        attempts = [Mock() for _ in range(2 if os.name == "nt" else 1)]
        for cap in attempts:
            cap.isOpened.return_value = False
        with patch.object(cv, "VideoCapture", side_effect=attempts):
            with self.assertRaisesRegex(OSError, "Cannot open camera 0"):
                run_live()
        for cap in attempts:
            cap.release.assert_called_once()
            cap.read.assert_not_called()

    def test_directshow_requests_mjpg_and_30_fps_at_720p(self):
        with patch.object(cv, "VideoCapture") as capture:
            cap = capture.return_value
            cap.getBackendName.return_value = "DSHOW"
            cap.read.return_value = True, np.zeros((720, 1280, 3), dtype=np.uint8)
            source = VideoSource(0)
            self.assertTrue(source.read()[0])
            source.release()
            cap.set.assert_any_call(cv.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set.assert_any_call(cv.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set.assert_any_call(cv.CAP_PROP_FPS, 30)
            cap.set.assert_any_call(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
            self.assertEqual(capture.call_count, 1)

    def test_unsupported_mjpg_retries_standard_720p(self):
        first, standard = Mock(), Mock()
        first.getBackendName.return_value = "DSHOW"
        first.read.return_value = False, None
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        standard.read.return_value = True, frame
        with patch.object(cv, "VideoCapture", side_effect=[first, standard]) as capture:
            source = VideoSource(1)
            self.assertIs(source.read()[1], frame)
            source.release()
            capture.assert_called_with(1, cv.CAP_DSHOW)
            first.release.assert_called_once()
            standard.set.assert_any_call(cv.CAP_PROP_FRAME_WIDTH, 1280)
            standard.set.assert_any_call(cv.CAP_PROP_FRAME_HEIGHT, 720)
            self.assertEqual(standard.set.call_count, 2)
            standard.release.assert_called_once()

    def test_camera_check_measures_real_loop_time_excluding_startup(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = [0.0]

        def read():
            clock[0] += 0.2 if stream.read.call_count <= 30 else 0.09
            return True, frame

        def wait(delay):
            clock[0] += 0.01
            return 27 if stream.read.call_count == 61 else -1

        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.time.perf_counter", side_effect=lambda: clock[0]), \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=wait), patch("builtins.print") as output:
            stream = source.return_value
            stream.camera = True
            stream.read.side_effect = read
            run_live()
        checks = [c.args[0] for c in output.call_args_list if "Camera check" in c.args[0]]
        self.assertEqual(len(checks), 1)
        self.assertIn("1280x720 | Median FPS: 10.0 | Read 90.0 ms", checks[0])
        self.assertIn("Display 10.0 ms", checks[0])

    @unittest.skipUnless(os.name == "nt", "DirectShow is specific to Windows")
    def test_windows_falls_back_to_msmf_on_same_camera(self):
        direct, media = Mock(), Mock()
        direct.isOpened.return_value = False
        media.getBackendName.return_value = "MSMF"
        media.read.return_value = True, np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch.object(cv, "VideoCapture", side_effect=[direct, media]) as capture:
            source = VideoSource(0)
            self.assertTrue(source.read()[0])
            source.release()
            self.assertEqual([call.args for call in capture.call_args_list], [(0, cv.CAP_DSHOW), (0, cv.CAP_MSMF)])
            direct.release.assert_called_once()
            media.release.assert_called_once()

    def test_camera_retries_same_device_at_default_size(self):
        first, retry = Mock(), Mock()
        first.read.return_value = False, None
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        retry.read.return_value = True, frame
        with patch.object(cv, "VideoCapture", side_effect=[first, retry]) as capture:
            source = VideoSource(0)
            ok, actual = source.read()
            self.assertTrue(ok)
            self.assertIs(actual, frame)
            source.release()
            self.assertEqual([call.args[0] for call in capture.call_args_list], [0, 0])
            first.release.assert_called_once()
            retry.set.assert_not_called()
            retry.release.assert_called_once()

    def test_camera_read_error_releases_device(self):
        with patch.object(cv, "VideoCapture") as capture, patch.object(cv, "destroyAllWindows"):
            first, retry = Mock(), Mock()
            capture.side_effect = [first, retry]
            first.read.return_value = retry.read.return_value = False, None
            with self.assertRaises(OSError):
                run_live(0)
            first.release.assert_called_once()
            retry.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
