"""Run python -m T2_5.measure to compare T2.5 decisions to known labels."""

import argparse
import csv
import os
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

APP = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch.grid import draw_grid_frame, find_grid_frame
from ar_wordsearch.video import IMAGE_TYPES, detection_copy
from T2_5.cases import cases


def read(path):
    frame = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    return frame


def samples(extra):
    # Only use previously reviewed photos. Raw S snapshots may contain anything.
    names = Path("T2_5/reference_grids.txt").read_text(encoding="utf-8").splitlines()
    for name in names:
        path = Path("snapshots") / name
        if path.is_file():
            yield "previous_grid", path.name, read(path), True
    for path in [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
                 Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]:
        if path.exists():
            yield "example", path.name, read(path), True
    for i, (name, frame, expected) in enumerate(cases(), 1):
        if i <= 7:
            Path("T2_5/demo").mkdir(exist_ok=True)
            if not cv.imwrite(f"T2_5/demo/{i:02d}_{name}.png", frame):
                raise OSError("Cannot write demo")
        yield "synthetic", name, frame, expected
    for folder in Path("../..").glob("CV_Lab5*/Images"):
        for name in ("chessboard.jpg", "circles.png", "numbers table.png",
                     "sudoku.jpg", "sudoku2.png", "table.png"):
            if (folder / name).exists():
                yield "lab", name, read(folder / name), False
    for group, folder, expected in [("negative", Path("T2_5/negatives"), False),
                                    ("positive", Path("T2_5/positives"), True),
                                    ("extra_negative", extra, False)]:
        if folder is not None and folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_TYPES:
                    yield group, p.name, read(p), expected


def panel(frame, quad, name, reason):
    canvas = np.full((362, 550, 3), (38, 29, 20), np.uint8)
    status = "ACCEPT" if quad is not None else "REJECT"
    color = (145, 235, 185) if quad is not None else (100, 162, 255)
    image = draw_grid_frame(frame, quad)
    canvas[64:350, 20:530] = cv.resize(image, (510, 286), interpolation=cv.INTER_AREA)
    for label, x, y, scale, ink in [(status, 20, 26, 0.65, color),
                                    (name, 132, 26, 0.65, (255, 255, 255)),
                                    (reason, 20, 51, 0.55, (215, 210, 205))]:
        cv.putText(canvas, label, (x, y), 0, scale, ink, 2 if y == 26 else 1, cv.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-negatives", type=Path, help="additional folder verified to contain no grids")
    extra = parser.parse_args().extra_negatives
    if extra:
        extra = extra.resolve()
        if not extra.is_dir():
            raise SystemExit("Missing extra negative folder")
    os.chdir(APP)
    rows, panels = [], []
    titles = {"letters": "Letter grid", "paragraph": "Text in a border", "empty": "Empty surface",
              "columns": "Two separate columns", "dots": "Repeated dots", "ruled": "Empty table"}
    for group, name, frame, expected in samples(extra):
        details = {}
        quad, score, tested = find_grid_frame(detection_copy(frame), frame.shape, details)
        accepted = quad is not None
        verdict = ("TP" if accepted else "FN") if expected else ("FP" if accepted else "TN")
        reason = details["reason"] or "Grid found"
        rows.append(dict(group=group, file=name, expected=int(expected), accepted=int(accepted),
                         result=verdict, reason=reason, candidates=tested, repeat=round(score, 4),
                         coverage=details["coverage"], variation=details["variation"]))
        if group == "synthetic" and name in titles:
            panels.append(panel(frame, quad, titles[name], reason))
    with open("T2_5/rejection.csv", "w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    view = np.vstack([np.hstack(panels[i:i+2]) for i in range(0, len(panels), 2)])
    if not cv.imwrite("T2_5/Rejection.png", view):
        raise OSError("Cannot write T2.5 illustration")
    for key in ("TP", "TN", "FP", "FN"):
        print(key, sum(row["result"] == key for row in rows))
    for row in rows:
        if row["result"] in ("FP", "FN"):
            print(row["result"], row["file"], row["reason"])


if __name__ == "__main__":
    main()
