"""Repeatable T1.2 comparison on a clean, dark-on-light printed puzzle."""

import argparse
import time

import cv2 as cv
import numpy as np

if __package__:
    from .preprocessing import FILTERS, apply_filter, binarize, psnr, simulate
else:
    from preprocessing import FILTERS, apply_filter, binarize, psnr, simulate


def compare(reference, size):
    print(f"Reference: {reference.shape[1]}x{reference.shape[0]} grayscale | size {size}x{size}")
    print("Effect            Filter       PSNR (dB)   Time (ms, median of 11)")
    for effect in ("Gaussian noise", "Salt & pepper", "Motion blur"):
        sample = simulate(reference, effect)
        for name in FILTERS:
            apply_filter(sample, name, size)  # Warm up before timing.
            times = []
            for _ in range(11):
                start = time.perf_counter()
                result = apply_filter(sample, name, size)
                times.append((time.perf_counter() - start) * 1000)
            print(f"{effect:17} {name:11} {psnr(reference, result):9.2f}   {np.median(times):8.3f}")

    # Only a proxy for ink on a clean black-on-white page, not recognition accuracy.
    ink = reference < 128
    print("Ink overlap (IoU) vs. clean page, without smoothing")
    for effect in ("Off", "Shadow"):
        sample = simulate(reference, effect)
        for mode in ("Otsu", "Adaptive"):
            binary, label = binarize(sample, mode)
            detected = binary == 0
            overlap = np.count_nonzero(ink & detected)
            union = np.count_nonzero(ink | detected)
            print(f"{effect:8} {label:24} {overlap / max(union, 1):.2%}")


def save_comparison(reference, path):
    """Show the input and the two outputs side by side at their native scale."""
    sample = simulate(reference, "Shadow")
    panels = [(sample, "Simulated shadow"), binarize(sample, "Otsu"), binarize(sample, "Adaptive")]
    output = []
    for image, label in panels:
        panel = cv.copyMakeBorder(image, 56, 4, 4, 4, cv.BORDER_CONSTANT, value=32)
        cv.putText(panel, label, (20, 36), cv.FONT_HERSHEY_SIMPLEX, 0.82, 255, 2, cv.LINE_AA)
        output.append(panel)
    if not cv.imwrite(path, cv.hconcat(output)):
        raise OSError(f"Cannot save {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=[3, 5], default=3)
    parser.add_argument("--comparison", help="Optional path for the shadow comparison PNG")
    parser.add_argument("image", nargs="?", default="Print_Tests/example_3/example_3.png")
    args = parser.parse_args()
    gray = cv.imread(args.image, cv.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error(f"Cannot read {args.image}. Run from WordSearch_App or pass a clean page.")
    if gray.shape[0] > 720:
        width = round(gray.shape[1] * 720 / gray.shape[0])
        gray = cv.resize(gray, (width, 720), interpolation=cv.INTER_AREA)
    compare(gray, args.size)
    if args.comparison:
        save_comparison(gray, args.comparison)
