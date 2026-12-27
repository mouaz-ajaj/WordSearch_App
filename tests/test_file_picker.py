"""File selection and still-image solving without a camera or display."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch import file_picker, video
from ar_wordsearch.ruled_photo import rectify_ruled_photo
from tests.test_dimensions import sample
from tests.test_grid import page


class PickerTests(unittest.TestCase):
    def test_cancel_either_dialog_and_allow_another_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            start = Path(folder) / "myTest"
            image = Path(folder) / "صورة.png"
            words = start / "قائمة.txt"
            with patch.object(file_picker, "TEST_DIR", start):
                ask = Mock(side_effect=["", str(image), "", str(image), str(words)])
                self.assertIsNone(file_picker.choose_pair(None, ask))
                self.assertIsNone(file_picker.choose_pair(None, ask))
                self.assertEqual(file_picker.choose_pair(None, ask), (image, words))
                self.assertEqual(ask.call_args_list[0].kwargs["initialdir"], str(start))
                self.assertEqual(ask.call_args.kwargs["initialdir"], str(image.parent))
                self.assertTrue(start.is_dir())

    def test_unicode_paths_and_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "ورقة ١.png"
            words = Path(folder) / "كلمات.txt"
            words.write_text("one\ntwo\nthree\nfour\nfive", encoding="utf-8-sig")
            image.touch()
            with self.assertRaisesRegex(ValueError, "Cannot read"):
                file_picker.read_pair(image, words)
            original = page()
            cv.imencode(".png", original)[1].tofile(image)
            frame, requested = file_picker.read_pair(image, words)
            np.testing.assert_array_equal(frame, original)
            self.assertEqual(requested[0], "ONE")
            words.write_text("one", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "5 to 10"):
                file_picker.read_pair(image, words)

    def test_no_camera_launch(self):
        with patch.object(sys, "argv", ["app", "--open"]), patch.object(video, "VideoSource") as cam, \
             patch.object(video, "open_photos") as picker:
            video.main()
            picker.assert_called_once_with(video.solve_photo)
            cam.assert_not_called()

    def test_click_while_paused_and_keyboard_return_to_same_frame(self):
        frame = page()
        original = frame.copy()
        keys = iter([ord("p"), -1, ord("i"), 27])

        def wait(delay):
            key = next(keys)
            if key == -1:
                callback = bind.call_args.args[1]
                callback(cv.EVENT_LBUTTONUP, 1190, 14, 0, None)
            return key

        with patch.object(video, "VideoSource") as stream, patch.object(video, "open_photos") as picker, \
             patch.object(cv, "imshow"), patch.object(cv, "setMouseCallback") as bind, \
             patch.object(cv, "waitKey", side_effect=wait), patch.object(cv, "destroyAllWindows"):
            stream.return_value.read.return_value = True, frame
            video.run_live()
            self.assertEqual(picker.call_count, 2)
            stream.return_value.read.assert_called_once()
            stream.return_value.release.assert_called_once()
            np.testing.assert_array_equal(frame, original)

    def test_curved_cells_and_rejection_of_empty_boxes(self):
        frame = sample(10, 12, ruled=True)
        y, x = np.indices(frame.shape[:2], np.float32)
        bent = cv.remap(frame, x, y-65*((x-640)/240)**2, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        _, layout = rectify_ruled_photo(bent)
        self.assertEqual((layout.rows, layout.cols), (10, 12))
        self.assertEqual(rectify_ruled_photo(page(kind="lines")), (None, None))
        with self.assertRaisesRegex(ValueError, "No readable grid"):
            video.solve_photo(page(kind="text"), ["TEST"], "test.txt")

    def test_selected_list_is_used_immediately(self):
        folder = APP / "Print_Tests" / "example_3"
        frame, words = file_picker.read_pair(folder / "example_3.png", folder / "words.txt")
        warped, solution = video.solve_photo(frame, words, "my words.txt")
        self.assertEqual(warped.shape[:2], (480, 480))
        self.assertEqual(solution.word_file, "my words.txt")
        self.assertEqual(tuple(r.word for r in solution.results), words)
        self.assertTrue(all(r.status == "exact" for r in solution.results))
