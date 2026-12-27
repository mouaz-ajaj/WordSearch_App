"""Offline geometry check. Run python -m T2_4.measure from WordSearch_App."""

import csv
import os
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch.cells import build_cell_map, save_cells
from ar_wordsearch.dimensions import fit_grid
from ar_wordsearch.grid import find_grid_frame
from ar_wordsearch.perspective import rectify_grid
from ar_wordsearch.video import detection_copy, warp_preview


def illustrate(frame, result, layout, cells):
    selected = ((layout.rows - 1) // 2, layout.cols // 2)
    cell = cells[selected]
    view = warp_preview(frame, result, layout=layout, cells=cells, selected=selected)
    header = np.full((84, view.shape[1], 3), (38, 29, 20), np.uint8)
    x, y = cell.image_center
    labels = [(24, 32, f"T2.4   /   Cell {selected}    +    {len(cell.neighbors)} neighbors"),
              (24, 65, f"Input center   ({x:.1f}, {y:.1f}) px"),
              (773, 32, f"Rectified grid    /    {layout.rows} x {layout.cols}"),
              (773, 65, f"Grid center   {cell.grid_center} px")]
    for x, y, label in labels:
        cv.putText(header, label, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.82 if y == 32 else 0.7,
                   (145, 235, 185) if y == 32 else (240, 245, 248), 2 if y == 32 else 1, cv.LINE_AA)
    if not cv.imwrite("T2_4/Cell_Map.png", np.vstack([header, view])):
        raise OSError("Cannot write illustration")
    save_cells("T2_4/example_2_cells.json", cells, layout)


def measure(path):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    result, layout = fit_grid(frame, rectify_grid(frame, quad))
    if layout is None:
        return dict(file=path.name, cells=0)
    times = []
    for _ in range(7):
        start = perf_counter()
        cells = build_cell_map(result, layout)
        times.append((perf_counter() - start) * 1000)
    rows, cols = layout.rows, layout.cols
    counts = {3: 0, 5: 0, 8: 0}
    for (r, c), cell in cells.items():
        expected = {(i, j) for i in range(max(0, r-1), min(rows, r+2))
                    for j in range(max(0, c-1), min(cols, c+2)) if (i, j) != (r, c)}
        if set(cell.neighbors.values()) != expected or len(cell.neighbors) != len(expected):
            raise AssertionError((path, r, c))
        counts[len(expected)] += 1
    centers = np.array([cell.grid_center for cell in cells.values()])
    image = np.array([cell.image_center for cell in cells.values()])
    back = cv.perspectiveTransform(image[None], result.H)[0]
    error = np.linalg.norm(centers - back, axis=1).max()
    if len(cells) != rows * cols or not error < 0.001:
        raise AssertionError((path, len(cells), error))
    if path.name == "example_2.jpg":
        illustrate(frame, result, layout, cells)
    return dict(file=path.name, rows=rows, cols=cols, cells=len(cells), corners=counts[3],
                edges=counts[5], interior=counts[8], max_round_trip_px=float(error),
                median_map_ms=round(float(np.median(times)), 3))


def main():
    os.chdir(APP)
    files = sorted(Path("snapshots").glob("frame_*.png"))
    files += [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
              Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    rows = [measure(p) for p in files if p.exists()]
    if not rows:
        raise SystemExit("No local photos or examples.")
    fields = ["file", "rows", "cols", "cells", "corners", "edges", "interior",
              "max_round_trip_px", "median_map_ms"]
    with open("T2_4/cell_results.csv", "w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Mapped {sum(r['cells'] for r in rows)} cells on "
          f"{sum(bool(r['cells']) for r in rows)}/{len(rows)} images.")


if __name__ == "__main__":
    main()
