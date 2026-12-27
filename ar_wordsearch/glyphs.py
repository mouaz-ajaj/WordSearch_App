"""T3.1: isolate and center ink from each grid cell. No letter decisions here."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


SIDE = 32
INK_SIZE = 24


@dataclass
class Glyph:
    gray: np.ndarray
    mask: np.ndarray
    component: np.ndarray
    normalized: np.ndarray
    status: str

    @property
    def valid(self):
        return self.status == "ok"


def components(mask):
    """Yield the coordinates of each 8-connected foreground component."""
    h, w = mask.shape
    # A black guard ring prevents horizontal wrapping at the edges.
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    stride = w + 2
    steps = (-stride-1, -stride, -stride+1, -1, 1, stride-1, stride, stride+1)
    remaining = bytearray(padded)
    for seed in np.flatnonzero(padded).tolist():
        if not remaining[seed]:
            continue
        remaining[seed] = 0
        stack = [seed]
        pixels = []
        while stack:
            p = stack.pop()
            pixels.append(p)
            for step in steps:
                q = p + step
                if remaining[q]:
                    remaining[q] = 0
                    stack.append(q)
        if len(pixels) >= 3:
            ys, xs = np.divmod(pixels, stride)
            yield ys - 1, xs - 1


def normalize(component):
    """Fit the tight bounding box to 24 px, leaving a margin on the 32 px tile."""
    output = np.zeros((SIDE, SIDE), np.uint8)
    ys, xs = np.nonzero(component)
    if not len(ys):
        return output
    crop = component[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    scale = INK_SIZE / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    mode = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    resized = cv.resize(crop, (width, height), interpolation=mode)
    _, binary = cv.threshold(resized, 127, 255, cv.THRESH_BINARY)
    x, y = (SIDE - width) // 2, (SIDE - height) // 2
    output[y:y+height, x:x+width] = binary
    return output


def ink_mask(gray, baseline=False):
    # Lab 7. Use local contrast so a shadow need not share the paper's threshold.
    smooth = cv.GaussianBlur(gray, (3, 3), 0)
    block, offset = (17, 4) if baseline else (21, 3)
    return cv.adaptiveThreshold(smooth, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv.THRESH_BINARY_INV, block, offset)


def isolate(gray, binary=None):
    """Process one square cell from the final warp, in grayscale."""
    h, w = gray.shape
    margin = max(1, round(min(h, w) * 0.10))
    mask = np.zeros_like(gray)
    chosen = np.zeros_like(gray)
    empty = np.zeros((SIDE, SIDE), np.uint8)
    # Ignore printed lines near the edges when grouping the ink.
    inner = gray[margin:-margin, margin:-margin]
    if not inner.size or np.ptp(inner) < 12:
        return Glyph(gray, mask, chosen, empty, "low contrast")
    if binary is None:
        binary = ink_mask(gray)
    ink = binary[margin:-margin, margin:-margin]
    mask[margin:-margin, margin:-margin] = ink
    area = cv.countNonZero(ink)
    if area < 0.015 * ink.size or area > 0.48 * ink.size:
        return Glyph(gray, mask, chosen, empty, "ink amount")

    # Prefer a large central mark over border fragments and scattered dust.
    best, score = None, 0
    for ys, xs in components(mask):
        if len(xs) < max(0.015 * ink.size, 0.45 * area):
            continue
        width, height = np.ptp(xs) + 1, np.ptp(ys) + 1
        if not 0.23 * min(w, h) <= max(width, height) <= 0.76 * max(w, h):
            continue
        dx = (xs.mean() + 0.5) / w - 0.5
        dy = (ys.mean() + 0.5) / h - 0.5
        if max(abs(dx), abs(dy)) > 0.25:
            continue
        value = len(xs) / (1 + 8 * (dx * dx + dy * dy))
        if value > score:
            score, best = value, (ys, xs)
    if best is None:
        return Glyph(gray, mask, chosen, empty, "no clear mark")
    chosen[best] = 255
    return Glyph(gray, mask, chosen, normalize(chosen), "ok")


def extract_glyphs(warped, cells, baseline=False, binary=None):
    """Keep the original (row, col) key even for an unusable cell."""
    if not cells:
        return {}
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    if binary is None:
        binary = ink_mask(gray, baseline)
    glyphs = {}
    for key, cell in cells.items():
        x0, y0, x1, y1 = cell.bounds
        glyphs[key] = isolate(gray[y0:y1, x0:x1], binary[y0:y1, x0:x1])
    return glyphs


def glyph_arrays(glyphs, layout):
    tiles = np.zeros((layout.rows, layout.cols, SIDE, SIDE), np.uint8)
    valid = np.zeros((layout.rows, layout.cols), bool)
    for key, glyph in glyphs.items():
        tiles[key] = glyph.normalized
        valid[key] = glyph.valid
    return tiles, valid


def glyph_preview(warped, layout, glyphs, selected):
    """Show the clean warp, intermediate masks, and the aligned tiles side by side."""
    canvas = np.full((528, 1280, 3), (38, 29, 20), np.uint8)
    tiles, valid = glyph_arrays(glyphs, layout)
    rows, cols = valid.shape
    board = tiles.transpose(0, 2, 1, 3).reshape(rows * SIDE, cols * SIDE)
    step = 504 // max(rows, cols)
    w, h = cols * step, rows * step
    y = (528 - h) // 2
    for center, image in [(280, warped), (1000, board)]:
        x = center - w // 2
        view = cv.resize(image, (w, h), interpolation=cv.INTER_NEAREST if image is board else cv.INTER_AREA)
        if view.ndim == 2:
            view = cv.cvtColor(view, cv.COLOR_GRAY2BGR)
        for r, c in zip(*np.where(~valid)):
            cv.rectangle(view, (c*step, r*step), ((c+1)*step-1, (r+1)*step-1), (65, 65, 220), 1)
        r, c = selected
        cv.rectangle(view, (c*step+1, r*step+1), ((c+1)*step-2, (r+1)*step-2), (0, 153, 255), 2)
        canvas[y:y+h, x:x+w] = view
    glyph = glyphs[selected]
    stages = [("Cell", glyph.gray), ("Threshold", glyph.mask),
              ("Component", glyph.component), ("32 x 32", glyph.normalized)]
    for i, (title, image) in enumerate(stages):
        y = i * 132
        tile = cv.resize(image, (96, 96), interpolation=cv.INTER_NEAREST)
        canvas[y+28:y+124, 592:688] = tile[:, :, None]
        width = cv.getTextSize(title, 0, 0.56, 1)[0][0]
        cv.putText(canvas, title, (640 - width//2, y+20), 0, 0.56, (200, 225, 240), 1, cv.LINE_AA)
    return canvas
