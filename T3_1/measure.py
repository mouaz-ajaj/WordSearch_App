"""Offline T3.1 measurements. These count extracted shapes, not correct letters."""

from collections import Counter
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
from ar_wordsearch.glyphs import extract_glyphs, glyph_arrays, glyph_preview
from ar_wordsearch.grid import find_grid_frame
from ar_wordsearch.perspective import rectify_grid
from ar_wordsearch.video import detection_copy


def illustrate(result, layout, glyphs):
    selected = (0, 1)
    preview = glyph_preview(result.warped, layout, glyphs, selected)
    header = np.full((84, 1280, 3), (38, 29, 20), np.uint8)
    entries = [(28, "T3.1   /   Rectified grid", f"{layout.rows} rows x {layout.cols} columns"),
               (555, "Cell (0, 1)", "Isolation steps"),
               (750, "Normalized shapes", "32 x 32 px     /     No letter labels yet")]
    for x, title, note in entries:
        cv.putText(header, title, (x, 34), 0, 0.85, (145, 235, 185), 2, cv.LINE_AA)
        cv.putText(header, note, (x, 68), 0, 0.65, (240, 245, 248), 1, cv.LINE_AA)
    if not cv.imwrite("T3_1/Glyph_Isolation.png", np.vstack([header, preview])):
        raise OSError("Cannot write illustration")
    tiles, valid = glyph_arrays(glyphs, layout)
    np.savez_compressed("T3_1/example_2_glyphs.npz", glyphs=tiles, glyph_valid=valid)


def measure(path, group):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    result, layout = fit_grid(frame, rectify_grid(frame, quad))
    row = dict(group=group, file=path.name, grid_found=int(layout is not None),
               cells=0, isolated=0, review=0)
    if layout is None:
        return row
    cells = build_cell_map(result, layout)
    times = []
    for _ in range(3):
        t = perf_counter()
        glyphs = extract_glyphs(result.warped, cells, baseline=True)
        times.append((perf_counter() - t) * 1000)
    counts = Counter(g.status for g in glyphs.values())
    row.update(cells=len(cells), isolated=counts["ok"], review=len(cells)-counts["ok"],
               low_contrast=counts["low contrast"], ink_amount=counts["ink amount"],
               no_clear_mark=counts["no clear mark"], median_ms=round(float(np.median(times)), 2))
    if path.name == "example_2.jpg":
        illustrate(result, layout, glyphs)
    return row


def main():
    os.chdir(APP)
    examples = [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
                Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    names = Path("T2_5/reference_grids.txt").read_text(encoding="utf-8").splitlines()
    photos = [Path("snapshots") / name for name in names]
    rows = []
    for group, paths in [("example", examples), ("camera", photos)]:
        values = [measure(path, group) for path in paths if path.is_file()]
        if values:
            rows.extend(values)
            print(group, "grids", sum(v["grid_found"] for v in values), "/", len(values),
                  "isolated", sum(v["isolated"] for v in values), "/", sum(v["cells"] for v in values),
                  "review", sum(v["review"] for v in values))
    if not rows:
        raise SystemExit("No images available.")
    fields = ["group", "file", "grid_found", "cells", "isolated", "review",
              "low_contrast", "ink_amount", "no_clear_mark", "median_ms"]
    with open("T3_1/glyph_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
