"""T1.3 offline checks. Run from WordSearch_App with python -m T1_3.analyze."""

import csv
import os
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP_DIR))

from ar_wordsearch.preprocessing import FILTERS, apply_filter, binarize, psnr, simulate


def save_csv(name, rows):
    with open(Path("T1_3") / name, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def black_pct(mask):
    return round(100 * np.mean(mask == 0), 3)


def compare_filters(shot, reference, roi):
    # Additional damage only. The camera frame has its own noise.
    rows = []
    for effect in ("Gaussian noise", "Salt & pepper", "Motion blur"):
        sample = simulate(reference, effect)
        for size in (3, 5):
            for name in FILTERS:
                if name == "Off" and size != 3:
                    continue
                result = apply_filter(sample, name, size)
                ms = []
                if name != "Off":
                    for _ in range(11):
                        start = perf_counter()
                        result = apply_filter(sample, name, size)
                        ms.append(1000 * (perf_counter() - start))
                rows.append(dict(shot=shot, effect=effect, filter=name,
                                 size=size if ms else 0,
                                 text_crop_psnr_db=round(psnr(reference[roi], result[roi]), 3),
                                 frame_filter_ms=round(float(np.median(ms)), 3) if ms else 0))
    return rows


def compare_masks(shot, gray, roi):
    # Apply both thresholds to the full photo BEFORE selecting the patch.
    global_mask, _ = binarize(gray, "Otsu")
    adaptive, _ = binarize(gray, "Adaptive")
    crop = gray[roi]
    crop_mask, _ = binarize(crop, "Otsu")
    row = dict(shot=shot, full_otsu_black_pct=black_pct(global_mask[roi]),
               full_adaptive_black_pct=black_pct(adaptive[roi]),
               crop_otsu_black_pct=black_pct(crop_mask))
    return row, [crop, global_mask[roi], adaptive[roi], crop_mask]


def preview(patches):
    titles = ["Camera crop", "Otsu / full frame", "Adaptive / full frame", "Otsu / crop only"]
    width, height = 360, 300
    canvas = np.full((100 + len(patches)*height, 94+4*width, 3), (48, 36, 23), np.uint8)
    def label(text, x, y, size, color):
        cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 2, cv.LINE_AA)
    white, green = (250, 245, 240), (195, 230, 130)
    label("T1.3   /   Same letters, different thresholds", 24, 36, 0.9, white)
    for col, title in enumerate(titles):
        label(title, 94+width*col, 78, 0.75, green)
    for i, (shot, images) in enumerate(patches):
        top = 94 + i*height
        label(shot, 20, top+148, 1, white)
        for col, img in enumerate(images):
            x = 94 + col*width
            zoom = cv.resize(img, (344, 280), interpolation=cv.INTER_NEAREST)
            canvas[top:top+280, x:x+344] = cv.cvtColor(zoom, cv.COLOR_GRAY2BGR)
    if not cv.imwrite("T1_3/Thresholds.png", canvas):
        raise OSError("Could not save comparison")


def main():
    with open("T1_3/shots.csv", encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f))
    scores, masks, patches = [], [], []
    for case in cases:
        shot = case["shot"]
        frame = cv.imread(str(Path("snapshots") / case["filename"]))
        if frame is None or frame.shape[:2] != (720, 1280):
            raise ValueError(f"Missing or unexpected resolution for shot {shot}")
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        # Manually selected for this experiment. Never used by the live application.
        x, y = int(case["x"]), int(case["y"])
        roi = np.s_[y-70:y+70, x-86:x+86]
        row, images = compare_masks(shot, gray, roi)
        masks.append(row)
        if shot in ("01", "02", "03", "06"):
            patches.append((shot, images))
        scores.extend(compare_filters(shot, gray, roi))
    save_csv("filters.csv", scores)
    save_csv("thresholds.csv", masks)
    preview(patches)
    print(len(cases), "shots,", len(scores), "filter measurements")


if __name__ == "__main__":
    os.chdir(APP_DIR)
    main()
