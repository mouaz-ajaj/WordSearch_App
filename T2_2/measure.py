"""Offline T2.2 validation. Run python -m T2_2.measure from WordSearch_App."""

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

from ar_wordsearch.grid import find_grid_frame
from ar_wordsearch.perspective import order_corners, rectify_grid
from ar_wordsearch.video import detection_copy, warp_preview


def measure(path):
    frame = cv.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot load {path}")
    small = detection_copy(frame)
    quad, _, _ = find_grid_frame(small, frame.shape)
    result = rectify_grid(frame, quad)
    if result is None:
        return dict(file=path.name, warped=0), None

    times = []
    for _ in range(7):
        tick = perf_counter()
        result = rectify_grid(frame, quad)
        times.append((perf_counter() - tick) * 1000)
    offsets = np.linalg.norm(result.corners - order_corners(quad), axis=1)
    # This checks numerical consistency, not manually annotated ground truth.
    width, height = result.warped.shape[1], result.warped.shape[0]
    xy = np.float64([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    mapped = cv.perspectiveTransform(result.corners[None].astype(np.float64), result.H)[0]
    target_error = np.linalg.norm(mapped - xy, axis=1).max()
    test = np.float32([[[40, 60], [170, 385], [320, 320], [590, 530]]])
    source = cv.perspectiveTransform(test, result.H_inv)
    back = cv.perspectiveTransform(source, result.H)
    error = np.linalg.norm(back - test, axis=2).max()
    row = dict(file=path.name, warped=1, refine_warp_ms=round(float(np.median(times)), 3),
               mean_shift_px=round(float(offsets.mean()), 4), max_target_error_px=float(target_error),
               max_round_trip_px=float(error))
    if path.name == "example_2.jpg":
        view = warp_preview(frame, result)
        header = np.full((60, view.shape[1], 3), (38, 29, 20), np.uint8)
        for x, label in [(30, "Camera   /   Ordered corners"), (770, "Rectified grid   /   640 x 640")]:
            cv.putText(header, label, (x, 40), cv.FONT_HERSHEY_SIMPLEX, 0.85, (145, 235, 185), 2, cv.LINE_AA)
        if not cv.imwrite("T2_2/Perspective_Warp.png", np.vstack([header, view])):
            raise OSError("Cannot save the comparison")
    return row, result


def measure_rotation(path):
    """Track corner identities through one simulated turn of the supplied first example."""
    sheet = cv.resize(cv.imread(str(path)), (528, 747), interpolation=cv.INTER_AREA)
    base = np.full((720, 1280, 3), 153, np.uint8)
    base[:, 376:904] = sheet[13:733]
    previous = initial = None
    with open("T2_2/rotation.csv", "w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["angle_degrees", "found", "max_error_vs_rotated_first_px"])
        for angle in range(0, 361, 5):
            turn = cv.getRotationMatrix2D((640, 315), angle, 1.0)
            frame = cv.warpAffine(base, turn, (1280, 720), borderValue=(153, 153, 153))
            quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
            result = rectify_grid(frame, quad, previous)
            if result is None:
                writer.writerow([angle, 0, ""])
                previous = None
                continue
            if angle == 0:
                initial = result.corners
            previous = result.corners
            error = ""
            if initial is not None:
                expected = cv.transform(initial[None], turn)[0]
                error = float(np.linalg.norm(previous - expected, axis=1).max())
            writer.writerow([angle, 1, error])


def main():
    os.chdir(APP)
    photos = sorted(Path("snapshots").glob("frame_*.png"))
    examples = [Path("../Examples/example_1.png"), Path("../Examples/example_2.jpg"),
                Path("Print_Tests/example_3/example_3.png"), Path("Print_Tests/example_4/example_4.png")]
    rows, matrices, times = [], {}, []
    for path in photos + examples:
        if not path.exists():
            continue
        row, result = measure(path)
        rows.append(row)
        if result is not None:
            if path in photos:
                times.append(row["refine_warp_ms"])
            for name in ("corners", "H", "H_inv"):
                matrices[f"{path.stem}_{name}"] = getattr(result, name)
    if not rows:
        raise SystemExit("No photos or examples.")
    with open("T2_2/warp_results.csv", "w", encoding="utf-8-sig", newline="") as out:
        fields = ["file", "warped", "refine_warp_ms", "mean_shift_px",
                  "max_target_error_px", "max_round_trip_px"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    np.savez("T2_2/transforms.npz", **matrices)
    print(f"Warped {sum(r['warped'] for r in rows)}/{len(rows)} images.")
    if times:
        print(f"Median refine + warp for camera photos: {np.median(times):.2f} ms")
    if examples[0].exists():
        measure_rotation(examples[0])


if __name__ == "__main__":
    main()
