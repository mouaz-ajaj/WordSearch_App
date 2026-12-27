"""Exact search, restricted alternatives, all angles, exports and UI state."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch.cells import DIRECTIONS, build_cell_map
from ar_wordsearch.glyphs import extract_glyphs
from ar_wordsearch.reader import Candidate, Reading, UNKNOWN, shape_scores
from ar_wordsearch.search import load_words, search_words
from ar_wordsearch.solver import Orientation, read_orientations, solve, solution_data, word_sources
from ar_wordsearch.video import run_live
from tests.test_dimensions import sample, detect_and_count


def cell(ch, alternatives="", score=0.96, review=False):
    choices = tuple(Candidate(c, score - 0.01*i) for i, c in enumerate(ch+alternatives))
    return Reading(ch, score, 0.01 if alternatives else 0.2, review, choices)


def grid(*rows):
    return {(r,c):cell(ch) for r,row in enumerate(rows) for c,ch in enumerate(row)}


class SearchTests(unittest.TestCase):
    def test_words_bom_case_and_invalid_file(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"words.txt"
            p.write_text("cat\n MOM\n\nApple\nDOG\nCat\n", encoding="utf-8-sig")
            self.assertEqual(load_words(p), ("CAT","MOM","APPLE","DOG","CAT"))
            for text in ["one\ntwo", "a\n"*11, "a\n"*4 + "123،..."]:
                p.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_words(p)

    def test_clean_numbered_words_before_counting(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "words.txt"
            text = ("1. segment,\n٢) bLoB،\n\n---\n 3 - meDian!\n٤٥٦\n"
                    "• HARRIS;\n5) La-Place\n6. RoB0ot\n\tcan ny\n"
                    "[otsu]\n...\nt3\n10. BLOB\n")
            p.write_text(text, encoding="utf-8-sig")
            self.assertEqual(load_words(p), ("SEGMENT", "BLOB", "MEDIAN", "HARRIS",
                                             "LAPLACE", "ROBOT", "CANNY", "OTSU", "T", "BLOB"))
            self.assertEqual(p.read_text(encoding="utf-8-sig"), text)

    def test_all_eight_directions_and_no_wrapping(self):
        for direction, (dr,dc) in DIRECTIONS.items():
            g = grid(*(["XXXXX"]*5))
            for i,ch in enumerate("CAT"):
                g[2+i*dr, 2+i*dc] = cell(ch)
            result = search_words(g, ["CAT"])[0]
            self.assertEqual(len(result.matches), 1)
            self.assertEqual(result.matches[0].direction, direction)
            self.assertEqual(result.matches[0].start, (2,2))
        self.assertFalse(search_words(grid("XXC", "ATX"), ["CAT"])[0].matches)

    def test_crossing_repeated_word_and_palindrome(self):
        g = grid("CAT", "ABA", "CAT")
        rows = search_words(g, ["CAT", "CAC", "TAB", "AAA", "CAT"])
        self.assertEqual(len(rows[0].matches), 2)
        self.assertEqual(rows[0], rows[-1])
        self.assertEqual(len(rows[1].matches), 1)
        self.assertEqual(rows[1].matches[0].cells, ((0,0),(1,0),(2,0)))
        self.assertEqual(rows[2].status, "missing")
        self.assertEqual(len(search_words(grid("AAAA"), ["AAA"])[0].matches), 2)
        self.assertEqual(len(search_words(g, ["A"])[0].matches), 4)

    def test_exact_wins_over_uncertain_copy(self):
        g = grid("CAMERA", "CAMFRA")
        g[1,3] = cell("F", "E", 0.85, True)
        result = search_words(g, ["CAMERA"])[0]
        self.assertEqual(result.status, "exact")
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].start, (0,0))

    def test_two_edits_at_start_and_end_and_no_mutation(self):
        g = grid("GAMERX")
        g[0,0] = cell("G", "C", 0.90, True)
        g[0,5] = cell("X", "ZA", 0.84, True)
        old = g.copy()
        self.assertEqual(search_words(g, ["CAMERA"], False)[0].status, "missing")
        result = search_words(g, ["CAMERA"])[0]
        self.assertEqual(result.status, "tentative")
        self.assertEqual([edit.rank for edit in result.matches[0].changes], [2,3])
        self.assertEqual(g, old)
        g[0,1] = cell("X", "A", 0.90, True)
        self.assertEqual(search_words(g, ["CAMERA"])[0].status, "missing")

    def test_reject_strong_unlisted_blank_and_overly_weak(self):
        g = grid("CAMFRA")
        for value in (cell("F","E"), cell("F","XYE",0.9,True), UNKNOWN,
                      cell("F","E",0.39,True), Reading("F",0.88,0.02,True,
                      (Candidate("F",0.88),Candidate("L",0.86),Candidate("E",0.59)))):
            g[0,3] = value
            self.assertEqual(search_words(g, ["CAMERA"])[0].status, "missing")
        g = {(0,i):cell(ch, "A" if i==1 else "", 0.66, True) for i,ch in enumerate("MXSK")}
        self.assertFalse(search_words(g, ["MASK"])[0].matches)

    def test_orientation_votes_by_distinct_word_and_tie(self):
        def view(deg, text):
            g = grid(text)
            return Orientation(deg, 1, len(text), g, {k:k for k in g})
        views = [view(0,"CATCATCAT"), view(90,"DOGCAT"), view(180,"ZZZ"), view(270,"ZZZ")]
        self.assertEqual(solve(views, ["CAT","CAT","DOG"]).view.clockwise, 90)
        tie = solve(views, ["ROBOT"])
        self.assertTrue(tie.ambiguous)
        self.assertEqual(tie.tied_angles, (0,90,180,270))

    def test_rectangular_original_positions_and_export(self):
        frame = sample(9,12)
        result, layout = detect_and_count(frame)
        cells = build_cell_map(result, layout)
        g = extract_glyphs(result.warped,cells)
        with patch("ar_wordsearch.solver.read_grid", side_effect=lambda tiles:dict.fromkeys(tiles, UNKNOWN)):
            views = read_orientations(g,layout)
        self.assertEqual([(v.rows,v.cols) for v in views], [(9,12),(12,9),(9,12),(12,9)])
        self.assertEqual([v.original[0,0] for v in views], [(0,0),(8,0),(8,11),(0,11)])
        views[1].readings.update(grid("CAT"))
        solution = solve(views, ["CAT"])
        hit = solution_data(solution,cells)["words"][0]["matches"][0]
        self.assertEqual(hit["warp_cells"], [(8,0),(7,0),(6,0)])
        self.assertEqual(hit["image_centers"][0], cells[8,0].image_center)
        self.assertEqual(solution.mapped_readings[7,0].letter, "A")

    def test_feature_checks_hole_and_tail(self):
        tile = np.zeros((32,32), np.uint8)
        cv.circle(tile,(15,15),10,255,2)
        cv.line(tile,(19,19),(26,26),255,3)
        scores = np.zeros(26)
        scores[14],scores[16] = 0.9,0.89
        self.assertEqual(shape_scores(scores,tile).argmax(),16)
        self.assertEqual(scores[14],0.9)

    def test_solve_toggle_list_cache_export_and_resume(self):
        source_dir = APP/"Print_Tests"/"example_3"
        frame = cv.imdecode(np.fromfile(source_dir/"example_3.png",np.uint8),cv.IMREAD_COLOR)
        self.assertEqual(word_sources(str(source_dir))[0],source_dir/"words.txt")
        with tempfile.TemporaryDirectory() as folder, \
             patch("ar_wordsearch.video.VideoSource") as src, \
             patch("ar_wordsearch.video.read_orientations",wraps=read_orientations) as rotations, \
             patch.object(cv,"imshow"), patch.object(cv,"destroyAllWindows"), \
             patch.object(cv,"waitKey",side_effect=list(map(ord,"fhve\thv eq"))):
            src.return_value.read.side_effect = [(True,frame),(True,np.zeros_like(frame)),(True,np.zeros_like(frame))]
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                run_live(str(source_dir))
                rotations.assert_called_once()
                folder = Path("warps")
                files = list(folder.glob("*.json"))
                self.assertEqual(len(files),1)
                meta = json.loads(files[0].read_text(encoding="utf8"))
                self.assertEqual(len(meta["solution"]["words"]),9)
                self.assertTrue(all(w["status"]=="exact" for w in meta["solution"]["words"]))
                self.assertEqual(len(list(folder.glob("*_solution.png"))),1)
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
