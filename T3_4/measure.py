"""Measure orientation and complete word paths, including uncertain matches."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP))

from T3_3.measure import detect, samples, write_table
from ar_wordsearch.glyphs import extract_glyphs
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import read_orientations, solve, solution_data, solution_preview


def reference_paths(ref, words):
    """Independently enumerate rows, columns and diagonals in both directions."""
    positions = np.arange(ref.size).reshape(ref.shape)
    lines = list(positions) + list(positions.T)
    for array in (positions, positions[:, ::-1]):
        for d in range(1-array.shape[0], array.shape[1]):
            lines.append(array.diagonal(d))
    paths = set()
    for line in lines:
        for seq in (line, line[::-1]):
            text = "".join(ref.flat[i] for i in seq)
            for word in words:
                pos = text.find(word)
                while pos >= 0:
                    keys = tuple(divmod(int(i), ref.shape[1]) for i in seq[pos:pos+len(word)])
                    if word == word[::-1]:
                        keys = min(keys, keys[::-1])
                    paths.add((word, keys))
                    pos = text.find(word, pos+1)
    return paths


def main():
    os.chdir(APP)
    rows, checks = [], []
    for group, path, ref, expected in samples():
        source = path.parent if group == "example" else Path("Print_Tests/example_4")
        words = load_words(source / "words.txt")
        truth = reference_paths(ref, words)
        raw = cv.imread(str(path))
        for turns in (range(4) if group == "example" else [0]):
            frame = np.rot90(raw, turns).copy()
            result, layout, cells = detect(frame)
            start = perf_counter()
            views = read_orientations(extract_glyphs(result.warped, cells), layout)
            tick = perf_counter()
            answer = solve(views, words, source.name+"/words.txt")
            end = perf_counter()
            angle = (expected + turns*90) % 360
            confident = not answer.ambiguous and answer.view.clockwise == angle
            outputs = [(item.word, item.status, match) for item in answer.results for match in item.matches]
            correct = {(w, m.cells) for w, _, m in outputs if confident and (w, m.cells) in truth}
            exact = sum(status == "exact" for _, status, _ in outputs)
            row = dict(group=group, file=path.name, expected_cw=angle, chosen_cw=answer.view.clockwise,
                       tied=int(answer.ambiguous), correct_angle=int(confident),
                       expected_paths=len(truth), exact=exact, check=len(outputs)-exact,
                       correct_paths=len(correct), false_paths=len(outputs)-len(correct),
                       missed=len(truth)-len(correct), search_ms=round((end-tick)*1000, 2),
                       total_ms=round((end-start)*1000, 2))
            rows.append(row)
            for item in answer.results:
                for m in item.matches or [None]:
                    checks.append(dict(file=path.name, expected_cw=angle, word=item.word,
                                       status=item.status, start=m.start if m else "",
                                       direction=m.direction if m else "",
                                       edits=len(m.changes) if m else 0,
                                       correct=int((item.word, m.cells) in correct) if m else
                                       int(not any(w == item.word for w, _ in truth))))
            if group == "example" and turns == 0:
                data = solution_data(answer, cells)
                Path(f"T3_4/{path.stem}_paths.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
                if path.stem == "example_2":
                    if not cv.imwrite("T3_4/Word_Search.png", solution_preview(result.warped, answer)):
                        raise OSError("Could not save the solution image")
            if group == "example" and (not confident or correct != truth or len(outputs) != len(truth)):
                print("Review", row, flush=True)
    write_table("T3_4/rotations.csv", rows)
    write_table("T3_5/word_results.csv", checks)
    for group in ("example", "camera"):
        sub = [r for r in rows if r["group"] == group]
        if sub:
            print(group, len(sub), {k:sum(r[k] for r in sub) for k in
                  ("correct_angle","tied","expected_paths","exact","check","correct_paths","false_paths")})
            print("Median search ms",np.median([r["search_ms"] for r in sub]),
                  "median including isolation + reading",np.median([r["total_ms"] for r in sub]))


if __name__ == "__main__":
    main()
