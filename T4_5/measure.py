"""T4.5 experiments. From the app directory run python -m T4_5.measure."""

from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch.glyphs import extract_glyphs
from ar_wordsearch.live import LOCK_FRAMES, VOTE_FRAMES, LiveSession, State
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import letter_rows, read_orientations, solve
from ar_wordsearch.video import detection_copy, solve_photo
from T3_3.measure import detect, write_table
from T3_4.measure import reference_paths
from tests.test_live import WORDS, example_frame


OUT = Path(__file__).resolve().parent
APP = OUT.parent


def known_cases():
    # Only use files with an independently labelled grid and a known orientation.
    names = (APP / "T2_5/reference_grids.txt").read_text(encoding="utf8").splitlines()
    names.extend(["frame_1798344626496963100.png", "frame_1798344629319676400.png"])
    blocks = (APP / "T3_2/reference_grids.txt").read_text(encoding="ascii").strip().split("\n\n")
    for index, name in enumerate(names, 1):
        path = APP / "snapshots" / name
        if not path.is_file():
            continue
        example = 3 if index > len(names)-2 else 4
        ref = np.array([list(line) for line in blocks[example-1].splitlines()])
        words = load_words(APP / "Print_Tests" / f"example_{example}" / "words.txt")
        frame = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
        yield index, frame, words, ref, 270 if index in (8, 9) else 0


def score(solution, angle, truth):
    correct = set()
    exact = set()
    wrong = set()
    for result in solution.results:
        for match in result.matches:
            key = (result.word, match.cells)
            if solution.ambiguous or solution.view.clockwise != angle or key not in truth:
                wrong.add(key)
            else:
                correct.add(key)
                if result.status == "exact":
                    exact.add(key)
    return correct, exact, wrong


def compare_photos():
    def correct_letters(answer, ref, angle):
        if answer.ambiguous or answer.view.clockwise != angle:
            return 0
        actual = np.array([list(line) for line in letter_rows(answer)])
        return int((actual == ref).sum()) if actual.shape == ref.shape else 0

    rows = []
    for index, frame, words, ref, angle in known_cases():
        grid, layout, cells = detect(frame)
        glyphs = extract_glyphs(grid.warped, cells)
        before = solve(read_orientations(glyphs, layout), words)
        _, after = solve_photo(frame, words, "words.txt")
        truth = reference_paths(ref, words)
        old, old_exact, old_wrong = score(before, angle, truth)
        new, new_exact, new_wrong = score(after, angle, truth)
        rows.append(dict(sample=index, expected=len(truth), cells=ref.size,
                         old_letters=correct_letters(before, ref, angle),
                         new_letters=correct_letters(after, ref, angle),
                         old_exact=len(old_exact), old_check=len(old-old_exact), old_false=len(old_wrong),
                         new_exact=len(new_exact), new_check=len(new-new_exact), new_false=len(new_wrong),
                         gained=" ".join(sorted(w for w, _ in new-old)),
                         lost=" ".join(sorted(w for w, _ in old-new))))
    return rows


def scene(frame, kind, i, total=24):
    """A 432 px grid. The moving square covers 6 x 6 cell areas at its peak."""
    image = frame.copy()
    t = i/(total-1)
    if kind == "block":
        side = round(216 * min(1, 4*t, 4*(1-t)))
        x = 424 + round(216*t)
        image[532-side:532, x:x+side] = (98, 145, 194)
    elif kind == "edge":
        image[100:532, 424:532] = (95, 140, 182)
    elif kind == "pen":
        x = 460 + round(250*t)
        cv.line(image, (x, 75), (x+100, 560), (40, 35, 30), 19, cv.LINE_AA)
    elif kind == "shadow":
        light = np.clip((np.arange(1280)-450-250*t)/100, 0, 1)
        image = np.uint8(image * (1-0.65*light[None, :, None]))
    elif kind == "step":
        image[:, 630:] = np.uint8(image[:, 630:] * 0.45)
    else:
        raise ValueError(kind)
    matrix = cv.getRotationMatrix2D((640, 316), 6*np.sin(2*np.pi*t), 1)
    matrix[:, 2] += [30*np.sin(2*np.pi*t), 10*np.sin(4*np.pi*t)]
    return cv.warpAffine(image, matrix, (1280, 720), borderValue=(180,)*3), matrix


def locked(frame):
    session = LiveSession(WORDS)
    for _ in range(LOCK_FRAMES + VOTE_FRAMES):
        session.step(frame, detection_copy(frame))
    if session.state is not State.TRACK:
        raise RuntimeError("Could not lock the unmodified page.")
    return session


def track():
    original = example_frame()
    rows = []
    for kind in ("block", "edge", "pen", "shadow", "step"):
        session = locked(original)
        reference = session.result.corners.copy()
        solution = session.solution
        for i in range(25):
            if i == 24:
                frame, matrix = original, np.eye(2, 3)
            else:
                frame, matrix = scene(original, kind, i)
            session.step(frame, detection_copy(frame))
            valid = session.state is State.TRACK and session.solution is solution
            error = ""
            if valid:
                expected = cv.transform(reference[None], matrix)[0]
                error = round(float(np.linalg.norm(session.result.corners-expected, axis=1).max()), 3)
            rows.append(dict(scene=kind, step=i, tracked=int(valid), max_error_px=error,
                             flagged_cells=int(session.covered.sum()) if valid else "",
                             searches=session.searches, reason="" if valid else session.note))
        print(kind, sum(r["tracked"] for r in rows[-25:]), "/25", flush=True)
    return rows


def main():
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(42)
    rows = compare_photos()
    if rows:
        write_table(OUT / "photos.csv", rows)
        print(len(rows), "photos", {k: sum(r[k] for r in rows) for k in rows[0] if k.startswith(("old", "new", "cells"))})
    write_table(OUT / "tracking.csv", track())


if __name__ == "__main__":
    main()
