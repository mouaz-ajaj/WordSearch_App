"""Offline T3.2 development check. The reader never imports the reference grids."""

import csv
import os
from pathlib import Path
import sys
from time import perf_counter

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
from ar_wordsearch.reader import read_grid, reading_arrays, reading_preview, template_bank
from ar_wordsearch.video import detection_copy


def illustration(result, layout, glyphs, readings):
    # A visually reviewed example of a close O versus Q decision.
    selected = (7, 9)
    body = reading_preview(result.warped, layout, glyphs, readings, selected)
    header = np.full((84, 1280, 3), (38, 29, 20), np.uint8)
    entries = [(24, "T3.2    /    Input", "Example 3    /    12 x 12"),
               (549, "Top matches", "Zero-based index"),
               (760, "Predicted letters", "Amber = review     /     ? = unknown")]
    for x, title, subtitle in entries:
        cv.putText(header, title, (x, 34), 0, 0.82, (145, 235, 185), 2, cv.LINE_AA)
        cv.putText(header, subtitle, (x, 68), 0, 0.62, (240, 245, 248), 1, cv.LINE_AA)
    if not cv.imwrite("T3_2/Letter_Reader.png", np.vstack([header, body])):
        raise OSError("Cannot save reader preview")


def evaluate(path, group, reference):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    result, layout = fit_grid(frame, rectify_grid(frame, quad))
    if layout is None or (layout.rows, layout.cols) != reference.shape:
        raise ValueError(f"Missing or incorrect grid dimensions for {path}")
    cells = build_cell_map(result, layout)
    glyphs = extract_glyphs(result.warped, cells, baseline=True)
    start = perf_counter()
    readings = read_grid(glyphs, use_shape=False, baseline=True)
    elapsed = (perf_counter() - start) * 1000
    arrays = reading_arrays(readings, layout)
    predicted = arrays["letters"]
    if path.name == "example_3.png":
        illustration(result, layout, glyphs, readings)
    # Count unknown cells as failures. The denominator is always the full grid.
    return dict(group=group, file=path.name, cells=reference.size,
                correct=int((predicted == reference).sum()),
                top3=int((arrays["candidates"] == reference[:, :, None]).any(axis=2).sum()),
                unknown=int((predicted == "?").sum()), review=int(arrays["review"].sum()),
                read_ms=round(elapsed, 2))


def main():
    os.chdir(APP)
    blocks = Path("T3_2/reference_grids.txt").read_text(encoding="ascii").strip().split("\n\n")
    labels = [np.array([list(row) for row in block.splitlines()]) for block in blocks]
    paths = [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
             Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    template_bank(True)
    rows = [evaluate(p, "example", ref) for p, ref in zip(paths, labels) if p.exists()]
    names = Path("T2_5/reference_grids.txt").read_text(encoding="utf-8").splitlines()
    # Two photos show the fourth puzzle sideways. Only rotate the reference labels
    # to score the positions. Do not rotate the input or perform T3.4 orientation.
    sideways = {"frame_1798274728814600600.png", "frame_1798274734705068300.png"}
    for name in names:
        p = Path("snapshots") / name
        if p.exists():
            if name in sideways:
                rows.append(evaluate(p, "sideways", np.rot90(labels[3], -1)))
            else:
                rows.append(evaluate(p, "upright", labels[3]))
    if not rows:
        raise SystemExit("No reference images available")
    with open("T3_2/reader_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for group in ("example", "upright", "sideways"):
        subset = [row for row in rows if row["group"] == group]
        if subset:
            print(group, {key: sum(row[key] for row in subset)
                          for key in ("cells", "correct", "top3", "unknown", "review")})
            print("Median read ms:", np.median([r["read_ms"] for r in subset]))


if __name__ == "__main__":
    main()
