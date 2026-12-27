"""Offline check of T2.3. Run from WordSearch_App with python -m T2_3.measure."""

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

from ar_wordsearch.dimensions import CELL_PX, fit_grid
from ar_wordsearch.grid import find_grid_frame
from ar_wordsearch.perspective import rectify_grid
from ar_wordsearch.video import detection_copy, warp_preview


def illustration(frame, result, layout):
    view = warp_preview(frame, result, layout=layout)
    header = np.full((78, view.shape[1], 3), (38, 29, 20), np.uint8)
    labels = [(32, 33, "T2.3    /    Input and detected frame"),
              (32, 65, "Top profile: columns     Left profile: rows"),
              (770, 33, f"{layout.rows} rows   x   {layout.cols} columns"),
              (770, 65, f"{layout.size[0]} x {layout.size[1]} px    /    {CELL_PX} x {CELL_PX} px per cell")]
    for x, y, label in labels:
        cv.putText(header, label, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.8 if y == 33 else 0.64,
                   (145, 235, 185) if y == 33 else (240, 245, 248), 2 if y == 33 else 1, cv.LINE_AA)
    return np.vstack([header, view])


def measure(path):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    initial = rectify_grid(frame, quad)
    result, layout = fit_grid(frame, initial)
    row = dict(file=path.name, detected=int(initial is not None), counted=int(layout is not None))
    if layout is None:
        return row, None
    times = []
    for _ in range(7):
        tick = perf_counter()
        fit_grid(frame, initial)
        times.append(1000 * (perf_counter() - tick))
    row.update(rows=layout.rows, cols=layout.cols, cell_px=CELL_PX,
               width=layout.size[0], height=layout.size[1],
               row_strength=round(float(layout.row_scores.max()), 4),
               col_strength=round(float(layout.col_scores.max()), 4),
               median_count_warp_ms=round(float(np.median(times)), 3))
    if path.name == "example_2.jpg":
        if not cv.imwrite("T2_3/Rows_Columns.png", illustration(frame, result, layout)):
            raise OSError("Cannot write illustration")
    return row, result


def main():
    os.chdir(APP)
    photos = sorted(Path("snapshots").glob("frame_*.png"))
    examples = [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
                Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    rows, arrays, times = [], {}, []
    for path in photos + examples:
        if not path.exists():
            continue
        row, result = measure(path)
        rows.append(row)
        if result is not None:
            for name in ("corners", "H", "H_inv"):
                arrays[f"{path.stem}_{name}"] = getattr(result, name)
            arrays[f"{path.stem}_shape"] = np.int32([row["rows"], row["cols"], CELL_PX])
            if path in photos:
                times.append(row["median_count_warp_ms"])
    if not rows:
        raise SystemExit("No local photos or examples.")
    fields = ["file", "detected", "counted", "rows", "cols", "cell_px", "width", "height",
              "row_strength", "col_strength", "median_count_warp_ms"]
    with open("T2_3/dimensions.csv", "w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    np.savez("T2_3/transforms.npz", **arrays)
    print(f"Counts available for {sum(r['counted'] for r in rows)}/{len(rows)} images.")
    if times:
        print(f"Median count + final warp for saved camera frames: {np.median(times):.2f} ms")


if __name__ == "__main__":
    main()
