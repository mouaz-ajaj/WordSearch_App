"""T1.2 checks without opening a camera."""

import os
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

from ar_wordsearch.preprocessing import Preprocessing, apply_filter, binarize, psnr, simulate
from ar_wordsearch.video import run_live


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((120, 200), 235, np.uint8)
        cv.putText(self.gray, "WORD", (8, 75), cv.FONT_HERSHEY_SIMPLEX, 1.8, 10, 3)
        self.frame = cv.cvtColor(self.gray, cv.COLOR_GRAY2BGR)

    def test_psnr_uses_signed_differences(self):
        dark = np.zeros_like(self.gray)
        bright = np.full_like(dark, 255)
        self.assertEqual(psnr(dark, dark), float("inf"))
        self.assertAlmostEqual(psnr(dark, bright), 0)
        self.assertAlmostEqual(psnr(bright, dark), 0)
        self.assertAlmostEqual(psnr(dark, dark + 10), 28.1308, places=4)
        with self.assertRaises(ValueError):
            psnr(dark, bright[:1])

    def test_effects_repeat_and_preserve_original(self):
        original = self.gray.copy()
        for effect in ("Gaussian noise", "Salt & pepper", "Shadow", "Motion blur"):
            sample = simulate(self.gray, effect)
            self.assertEqual(sample.dtype, np.uint8)
            self.assertFalse(np.array_equal(sample, original))
            np.testing.assert_array_equal(sample, simulate(self.gray, effect))
        np.testing.assert_array_equal(original, self.gray)

    def test_filter_keys_start_from_same_input(self):
        controls = Preprocessing()
        controls.select("n")
        noisy = simulate(self.gray, "Gaussian noise")
        for size in (3, 5):
            for key, name in enumerate(("Off", "Gaussian", "Median", "Bilateral")):
                controls.select(str(key))
                images, info = controls.process(self.frame)
                expected = apply_filter(noisy, name, size)
                np.testing.assert_array_equal(images[0], expected)
                self.assertIn(f"{psnr(self.gray, expected):.2f} dB", info[0])
            controls.select("k")
        controls.select("n")
        self.assertEqual(controls.effect, "Salt & pepper")
        controls.select("n")
        self.assertEqual(controls.effect, "Off")

    def test_thresholds_share_filtered_input_and_keep_psnr_before_threshold(self):
        controls = Preprocessing()
        for key in "n2c":
            controls.select(key)
        panels, info = controls.process(self.frame)
        filtered = cv.medianBlur(simulate(self.gray, "Gaussian noise"), 3)
        self.assertIn(f"{psnr(self.gray, filtered):.2f} dB", info[0])
        self.assertEqual(len(panels), 2)
        for key, panel, mode in zip("oa", panels, ("Otsu", "Adaptive")):
            np.testing.assert_array_equal(panel, binarize(filtered, mode)[0])
            self.assertEqual(set(np.unique(panel)), {0, 255})
            controls.select(key)
            single, _ = controls.process(self.frame)
            np.testing.assert_array_equal(single[0], panel)
        controls.select("t")
        np.testing.assert_array_equal(controls.process(self.frame)[0][0], filtered)

    def test_no_unjustified_psnr_and_reset(self):
        controls = Preprocessing()
        for key in "13lca":
            controls.select(key)
            _, info = controls.process(self.frame)
            self.assertNotIn("PSNR", " ".join(info))
        controls.select("b")
        self.assertEqual(controls.effect, "Motion blur")
        controls.select("r")
        images, info = controls.process(self.frame)
        self.assertIs(images[0], self.frame)
        self.assertEqual(info, [])

    def test_pause_compare_mirror_and_save_raw(self):
        frame = cv.resize(self.frame, (640, 360))
        frame[220:260, 10:65] = (20, 50, 200)
        original = frame.copy()
        keys = list(map(ord, " 1nCmkSraq"))
        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch.object(cv, "imshow") as show, patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=keys), \
             patch("ar_wordsearch.video.save_snapshot", return_value="raw.png") as save:
            source.return_value.read.return_value = True, frame
            run_live()
            source.return_value.read.assert_called_once()
            save.assert_called_once()
            np.testing.assert_array_equal(save.call_args.args[0], original)
            np.testing.assert_array_equal(frame, original)
            left_and_right = show.call_args_list[4].args[1]
            mirrored = show.call_args_list[5].args[1]
            self.assertEqual(left_and_right.shape[1], 1280)
            for start in (0, 640):
                panel = left_and_right[-360:, start:start+640]
                np.testing.assert_array_equal(mirrored[-360:, start:start+640], panel[:, ::-1])


if __name__ == "__main__":
    unittest.main()
