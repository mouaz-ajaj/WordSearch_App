"""Re-run T2.1 on local photos and examples without exporting camera frames."""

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

from ar_wordsearch.grid import find_grid_frame, draw_grid_frame
from ar_wordsearch.video import detection_copy


def measure(path):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot load {path}")
    small = detection_copy(frame)
    find_grid_frame(small, frame.shape)
    samples = []
    for _ in range(7):
        start = perf_counter()
        quad, score, count = find_grid_frame(small, frame.shape)
        samples.append((perf_counter() - start) * 1000)
    row = dict(file=path.name, found=int(quad is not None), candidates=count,
               score=round(score, 4), median_detection_ms=round(float(np.median(samples)), 3))
    if quad is not None:
        for k, (x, y) in enumerate(quad, 1):
            row[f"x{k}"] = float(x)
            row[f"y{k}"] = float(y)
    if path.name == "example_2.jpg":
        if not cv.imwrite("T2_1/Grid_Frame.png", draw_grid_frame(frame, quad)):
            raise OSError("Could not save preview")
    return row


def main():
    os.chdir(APP)
    photos = sorted(Path("snapshots").glob("frame_*.png"))
    examples = [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
                Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    rows = [measure(p) for p in photos + examples if p.exists()]
    if not rows:
        raise SystemExit("No input photos or examples.")
    fields = ["file", "found", "candidates", "score", "median_detection_ms"]
    fields.extend(f"{axis}{i}" for i in range(1, 5) for axis in "xy")
    with open("T2_1/grid_results.csv", "w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Proposed a grid for {sum(r['found'] for r in rows)}/{len(rows)} images.")
    if photos:
        times = [row["median_detection_ms"] for row in rows[:len(photos)]]
        print(f"Camera photos only: median detection {np.median(times):.2f} ms")


if __name__ == "__main__":
    main()
