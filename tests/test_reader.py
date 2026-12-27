"""T3.2. Tests use rendered data and never depend on the example answer files."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ar_wordsearch.glyphs import isolate
from ar_wordsearch.reader import (ALPHABET, FONTS, STROKES, UNKNOWN, centered_vectors,
                                  rank_letters, read_grid, refine_scores, template_bank)
from ar_wordsearch.video import run_live, warp_screen
from tests.test_dimensions import sample


class ReaderTests(unittest.TestCase):
    def test_bank_has_four_fonts_and_two_weights(self):
        tiles, vectors = template_bank()
        self.assertEqual(len(set(FONTS)), 4)
        self.assertEqual(len(STROKES), 2)
        self.assertEqual(tiles.shape, (208, 32, 32))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)

    def test_centered_batch_agrees_with_lab6(self):
        tiles, vectors = template_bank()
        image = np.roll(tiles[0], 1, axis=0)
        scores = centered_vectors([image]) @ vectors.T
        ref = [cv.matchTemplate(image, t, cv.TM_CCOEFF_NORMED)[0, 0] for t in tiles]
        np.testing.assert_allclose(scores[0], ref, atol=2e-5)

    def test_best_three_letters_are_distinct(self):
        scores = np.zeros((8, 26), np.float32)
        scores[:, 0] = 0.90
        scores[0, 2], scores[3, 15] = 0.89, 0.75
        result = rank_letters(scores)
        self.assertEqual([c.letter for c in result.candidates], ["A", "C", "P"])
        self.assertTrue(result.review)
        self.assertAlmostEqual(result.gap, 0.01, places=5)
        self.assertAlmostEqual(result.confidence, 0.90, places=5)

    def test_batched_shifts_match_individual_template_search_across_batches(self):
        tiles, vectors = template_bank()
        images = [np.roll(t, 1, axis=i % 2) for i, t in enumerate(tiles[:67])]
        actual = centered_vectors(images) @ vectors.T
        expected = actual.copy()
        for image, scores in zip(images, expected):
            by_style = scores.reshape(-1, 26)
            letters = np.argsort(-by_style.max(axis=0))[:6]
            styles = np.argsort(-by_style[:, letters], axis=0)[:2]
            padded = np.pad(image, 1)
            for index in (styles * 26 + letters).ravel():
                scores[index] = cv.matchTemplate(padded, tiles[index], cv.TM_CCOEFF_NORMED).max()
        refine_scores(images, actual, vectors)
        np.testing.assert_allclose(actual, expected, atol=2e-5)

    def test_weak_score_does_not_force_a_letter(self):
        result = rank_letters(np.full((8, 26), 0.2))
        self.assertEqual(result.letter, "?")
        self.assertEqual(len(result.candidates), 3)
        self.assertTrue(result.review)
        self.assertEqual(read_grid({}), {})
        blank = isolate(np.full((40, 40), 230, np.uint8))
        self.assertEqual(read_grid({(3, 2): blank}), {(3, 2): UNKNOWN})

    def test_full_alphabet_not_tied_to_absolute_location(self):
        glyphs = {}
        for i, letter in enumerate(ALPHABET):
            paper = np.full((40, 40), 245, np.uint8)
            (w, h), _ = cv.getTextSize(letter, FONTS[0], 0.82, 2)
            cv.putText(paper, letter, ((40-w)//2+1, (40+h)//2-1), FONTS[0],
                       0.82, 15, 2, cv.LINE_AA)
            glyphs[1, i] = isolate(paper)
        results = read_grid(glyphs)
        self.assertEqual("".join(results[k].letter for k in glyphs), ALPHABET)
        for item in results.values():
            self.assertEqual(len({c.letter for c in item.candidates}), 3)
            scores = [c.score for c in item.candidates]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertTrue(all(-1 <= s <= 1 for s in scores))

    def test_switching_modes_export_and_frame_loss(self):
        frame = sample(9, 12)
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.read_grid", wraps=read_grid) as read, \
             patch("ar_wordsearch.video.warp_screen", wraps=warp_screen) as render, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=list(map(ord, "fh62fhe eq"))):
            source.return_value.read.side_effect = [(True, frame), (True, np.zeros_like(frame)),
                                                     (True, np.zeros_like(frame))]
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                run_live()
                read.assert_called_once()
                self.assertIsNone(render.call_args.kwargs["readings"])
                files = list(Path("warps").glob("*.txt"))
                self.assertEqual(len(files), 1)
                lines = files[0].read_text().splitlines()
                self.assertEqual(len(lines), 9)
                self.assertTrue(all(len(row) == 12 for row in lines))
                meta = json.loads(files[0].with_suffix(".json").read_text(encoding="utf8"))
                with np.load(files[0].with_suffix(".npz")) as a:
                    self.assertEqual(a["candidates"].shape, (9, 12, 3))
                    self.assertEqual(a["candidate_scores"].shape, (9, 12, 3))
                    self.assertEqual(a["review"].dtype, bool)
                    for cell in meta["cells"]:
                        r, c = cell["row"], cell["col"]
                        self.assertEqual(lines[r][c], cell["reading"]["letter"])
                        self.assertEqual(lines[r][c], a["letters"][r, c])
                        np.testing.assert_allclose(a["confidence"][r, c], cell["reading"]["confidence"])
            finally:
                os.chdir(cwd)

    def test_read_mode_waits_for_valid_grid(self):
        frame = sample(10, 12)
        with patch("ar_wordsearch.video.VideoSource") as source, \
             patch("ar_wordsearch.video.read_grid", wraps=read_grid) as read, \
             patch.object(cv, "imshow"), patch.object(cv, "destroyAllWindows"), \
             patch.object(cv, "waitKey", side_effect=[-1, ord("4"), ord("q")]):
            source.return_value.read.side_effect = [(True, np.zeros_like(frame)), (True, frame)]
            run_live(read=True)
            read.assert_called_once()
            self.assertEqual(source.return_value.read.call_count, 2)


if __name__ == "__main__":
    unittest.main()
