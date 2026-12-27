"""Compare the T3.2 baseline, revised threshold, and shape checks on labeled cells."""

from collections import Counter
import csv
import os
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch.cells import build_cell_map
from ar_wordsearch.dimensions import fit_grid
from ar_wordsearch.glyphs import extract_glyphs
from ar_wordsearch.grid import find_grid_frame
from ar_wordsearch.perspective import rectify_grid
from ar_wordsearch.reader import ALPHABET, read_grid
from ar_wordsearch.video import detection_copy


def samples():
    blocks = Path("T3_2/reference_grids.txt").read_text(encoding="ascii").strip().split("\n\n")
    labels = [np.array([list(row) for row in b.splitlines()]) for b in blocks]
    examples = [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
                Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    for path, ref in zip(examples, labels):
        if path.exists():
            yield "example", path, ref, 0
    names = Path("T2_5/reference_grids.txt").read_text(encoding="utf8").splitlines()
    sideways = {"frame_1798274728814600600.png", "frame_1798274734705068300.png"}
    for name in names:
        path = Path("snapshots") / name
        if path.exists():
            yield "camera", path, labels[3], 270 if name in sideways else 0


def detect(frame):
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    result, layout = fit_grid(frame, rectify_grid(frame, quad))
    if layout is None:
        raise ValueError("T2 could not find a grid.")
    return result, layout, build_cell_map(result, layout)


def synthetic():
    # Fixed extra evaluation grid. Independent of the real reference files.
    rng = np.random.default_rng(352)
    labels = np.array(list(ALPHABET) * 4)
    rng.shuffle(labels)
    ref = labels.reshape(8, 13)
    paper = np.full((320, 520), 220, np.uint8)
    for (r, c), ch in np.ndenumerate(ref):
        scale = float(rng.uniform(0.68, 0.85))
        font = int(rng.choice([cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX]))
        (w, h), _ = cv.getTextSize(str(ch), font, scale, 2)
        pos = (40*c + (40-w)//2 + int(rng.integers(-2, 3)), 40*r + (40+h)//2)
        cv.putText(paper, str(ch), pos, font, scale, 40, 2, cv.LINE_AA)
    paper = cv.GaussianBlur(paper, (5, 5), 1.1)
    noisy = np.clip(paper.astype(float) + rng.normal(0, 3, paper.shape), 0, 255).astype(np.uint8)
    from ar_wordsearch.dimensions import Dimensions
    from ar_wordsearch.perspective import warp_from_corners
    corners = np.float32([[0, 0], [519, 0], [519, 319], [0, 319]])
    result = warp_from_corners(noisy, corners, (520, 320))
    layout = Dimensions(8, 13, None, None, None, None)
    return ref, noisy, build_cell_map(result, layout)


def write_table(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.chdir(APP)
    rows, mistakes = [], []
    matrices = {name: Counter() for name in ("baseline", "threshold_only", "enhanced")}

    def compare(group, name, ref, image, cells):
        old = extract_glyphs(image, cells, baseline=True)
        new = extract_glyphs(image, cells)
        runs = [read_grid(old, use_shape=False, baseline=True),
                read_grid(new, use_shape=False), read_grid(new)]
        result = dict(group=group, file=name, total=ref.size)
        for stage, predictions in zip(matrices, runs):
            matrices[stage].update((ref[k], v.letter) for k, v in predictions.items())
            result[stage] = sum(int(ref[k] == v.letter) for k, v in predictions.items())
        result["unknown"] = sum(item.letter == "?" for item in runs[-1].values())
        rows.append(result)
        for k in cells:
            a, b, c = (run[k] for run in runs)
            if a.letter != ref[k] or c.letter != ref[k]:
                mistakes.append(dict(file=name, row=k[0], col=k[1], actual=ref[k], before=a.letter,
                                     threshold_only=b.letter, after=c.letter, mask=new[k].status,
                                     candidates=" ".join(f"{v.letter}={v.score:.3f}" for v in c.candidates)))

    for group, path, ref, cw in samples():
        result, layout, cells = detect(cv.imread(str(path)))
        if (layout.rows, layout.cols) != ref.shape:
            raise ValueError(f"Incorrect count for {path}")
        # Fixed reference orientation isolates recognition errors from orientation errors.
        compare(group, path.name, ref, np.rot90(result.warped, -(cw//90)).copy(), cells)
    compare("synthetic", "extra_8x13", *synthetic())
    write_table("T3_3/accuracy.csv", rows)
    if mistakes:
        write_table("T3_3/errors.csv", mistakes)
    for stage, matrix in matrices.items():
        table = [dict(actual=ch, **{p: matrix[ch, p] for p in ALPHABET+"?"}) for ch in ALPHABET]
        write_table(f"T3_3/confusion_{stage}.csv", table)
        print(stage, [(str(a)+">"+b, n) for (a,b), n in matrix.most_common() if a!=b and b!="?"][:8])
    for group in ("example", "camera", "synthetic"):
        subset = [r for r in rows if r["group"] == group]
        print(group, [sum(r[k] for r in subset) for k in ("total", *matrices, "unknown")])


if __name__ == "__main__":
    main()
