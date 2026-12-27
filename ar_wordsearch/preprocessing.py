"""T1.2 experiments on an unmarked, full-resolution grayscale frame."""

import time
from functools import lru_cache

import cv2 as cv
import numpy as np


FILTERS = ("Off", "Gaussian", "Median", "Bilateral")
NOISE = ("Off", "Gaussian noise", "Salt & pepper")
BLOCK_SIZE, C = 31, 7


def psnr(reference, result):
    """Peak signal-to-noise ratio for two matching 8-bit grayscale images."""
    if reference.shape != result.shape:
        raise ValueError("PSNR needs two images of the same shape.")
    difference = reference.astype(np.float32) - result.astype(np.float32)
    mse = np.mean(difference ** 2, dtype=np.float64)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255 ** 2 / mse)


def apply_filter(gray, name, size=3):
    if name == "Off":
        return gray
    if name == "Gaussian":
        return cv.GaussianBlur(gray, (size, size), sigmaX=0)
    if name == "Median":
        return cv.medianBlur(gray, size)
    if name == "Bilateral":
        # Neighbors get less weight when far away or very different in brightness.
        return cv.bilateralFilter(gray, d=size, sigmaColor=40, sigmaSpace=3)
    raise ValueError(f"Unknown filter: {name}")


def binarize(gray, name):
    if name == "Otsu":
        value, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        return binary, f"Otsu T={int(value)}"
    if name == "Adaptive":
        binary = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv.THRESH_BINARY, BLOCK_SIZE, C)
        return binary, f"Adaptive {BLOCK_SIZE}x{BLOCK_SIZE} C={C}"
    raise ValueError(f"Unknown threshold: {name}")


@lru_cache(maxsize=1)
def noise_pattern(shape, name):
    # Keep the same test pattern while switching filters. No frames are cached.
    rng = np.random.default_rng(42)
    if name == "Gaussian noise":
        return np.rint(rng.normal(0, 20, shape)).astype(np.int16)
    return rng.integers(0, 100, shape, dtype=np.uint8)


def simulate(gray, effect):
    if effect == "Off":
        return gray
    if effect == "Gaussian noise":
        return cv.add(gray, noise_pattern(gray.shape, effect), dtype=cv.CV_8U)
    if effect == "Salt & pepper":
        pattern = noise_pattern(gray.shape, effect)
        noisy = gray.copy()
        noisy[pattern < 2] = 0
        noisy[pattern >= 98] = 255
        return noisy
    if effect == "Motion blur":
        kernel = np.ones((1, 9), np.float32) / 9
        return cv.filter2D(gray, -1, kernel)
    if effect == "Shadow":
        # Vary the illumination gradually from 25% to 100% across the page.
        light = np.linspace(0.25, 1, gray.shape[1], dtype=np.float32)
        return (gray * light).astype(np.uint8)
    raise ValueError(f"Unknown effect: {effect}")


class Preprocessing:
    """Filter and threshold selections are independent, even while paused."""

    def __init__(self):
        self.size = 3
        self.filter = "Off"
        self.threshold = "Off"
        self.effect = "Off"

    def select(self, key):
        if key in ("0", "1", "2", "3"):
            self.filter = FILTERS[int(key)]
        elif key == "k":
            self.size = 5 if self.size == 3 else 3
        elif key in ("o", "a", "c", "t"):
            self.threshold = {"o": "Otsu", "a": "Adaptive", "c": "Compare", "t": "Off"}[key]
        elif key == "n":
            index = NOISE.index(self.effect) if self.effect in NOISE else 0
            self.effect = NOISE[(index + 1) % len(NOISE)]
        elif key in ("b", "l"):
            effect = "Motion blur" if key == "b" else "Shadow"
            self.effect = "Off" if self.effect == effect else effect
        elif key == "r":
            self.filter = self.threshold = self.effect = "Off"
            self.size = 3
        else:
            return False
        return True

    def process(self, frame):
        if self.filter == self.threshold == self.effect == "Off":
            return (frame,), []
        reference = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        sample = simulate(reference, self.effect)
        start = time.perf_counter()
        filtered = apply_filter(sample, self.filter, self.size)
        filter_ms = (time.perf_counter() - start) * 1000
        info = f"Effect: {self.effect}   Filter: {self.filter}"
        if self.filter != "Off":
            info += f" {self.size}x{self.size}  {filter_ms:.2f} ms"
        if self.effect in ("Gaussian noise", "Salt & pepper", "Motion blur"):
            # Compare before thresholding, using the same frame before synthetic damage.
            info += f"   PSNR: {psnr(reference, filtered):.2f} dB"
        if self.threshold == "Off":
            return (filtered,), [info, "Grayscale   Threshold: Off"]
        modes = ("Otsu", "Adaptive") if self.threshold == "Compare" else (self.threshold,)
        images, labels = [], []
        for mode in modes:
            start = time.perf_counter()
            image, label = binarize(filtered, mode)
            elapsed = (time.perf_counter() - start) * 1000
            images.append(image)
            labels.append(f"{label}  {elapsed:.2f} ms")
        return tuple(images), [info] + labels
