"""T2.3: infer grid dimensions from the rectified image, then warp square cells."""

from dataclasses import dataclass
from typing import Optional

import cv2 as cv
import numpy as np

if __package__:
    from .grid import MIN_COUNT, MAX_COUNT, ink_mask, letter_bounds, projection_evidence, remove_grid_lines
    from .perspective import warp_from_corners
else:
    from grid import MIN_COUNT, MAX_COUNT, ink_mask, letter_bounds, projection_evidence, remove_grid_lines
    from perspective import warp_from_corners


CELL_PX = 40  # Output resolution only. No prior knowledge of the number of cells.


@dataclass
class Dimensions:
    rows: int
    cols: int
    row_profile: np.ndarray
    col_profile: np.ndarray
    row_scores: np.ndarray
    col_scores: np.ndarray
    bounds: Optional[tuple] = None  # x0, y0, x1, y1 (exclusive) in the temporary warp

    @property
    def size(self):
        # OpenCV expects width first, then height.
        return self.cols * CELL_PX, self.rows * CELL_PX


def best_count(scores):
    """Return the dominant repeat count only when it is clear enough."""
    winner, runner_up = np.argsort(scores)[-2:][::-1]
    if scores[winner] < 0.22 or scores[winner] - scores[runner_up] < 0.05:
        return None
    return int(winner) + MIN_COUNT


def count_dimensions(warped):
    """Measure the two directions independently on the temporary T2.2 warp."""
    if warped is None or min(warped.shape[:2]) < MAX_COUNT * 2 + 1:
        return None
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    ink = ink_mask(gray, 7)
    # Erase the outer frame before estimating the extent of the letters.
    margin = max(1, round(min(gray.shape) * 0.018))
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    ink = remove_grid_lines(ink)
    bounds = letter_bounds(ink)
    if bounds is not None:
        x0, y0, x1, y1 = bounds
        ink = ink[y0:y1, x0:x1]
    if not 0.02 <= ink.mean() / 255 <= 0.45:
        return None
    row_profile, row_scores = projection_evidence(ink.T)
    col_profile, col_scores = projection_evidence(ink)
    rows = best_count(row_scores)
    cols = best_count(col_scores)
    if rows is None or cols is None:
        return None
    return Dimensions(rows, cols, row_profile, col_profile, row_scores, col_scores, bounds)


def fit_grid(frame, initial):
    """Return the final transform and layout, or keep the preview without guessing."""
    if initial is None:
        return None, None
    layout = count_dimensions(initial.warped)
    if layout is None:
        return initial, None
    # Sample the full camera image once for the final result. Do not stretch a preview.
    corners = initial.corners
    if layout.bounds is not None:
        x0, y0, x1, y1 = layout.bounds
        target = np.float32([[x0, y0], [x1-1, y0], [x1-1, y1-1], [x0, y1-1]])
        corners = cv.perspectiveTransform(target[None], initial.H_inv)[0]
    final = warp_from_corners(frame, corners, layout.size)
    if final is None:
        return initial, None
    return final, layout


def draw_dimensions(warped, layout, side=512):
    """Draw the measured projections along the top and left, preserving square cells."""
    panel = np.full((side, side, 3), (38, 29, 20), dtype=np.uint8)
    cell = (side - 48) // max(layout.rows, layout.cols)
    w, h = layout.cols * cell, layout.rows * cell
    x, y = (side - w + 44) // 2, (side - h + 44) // 2
    image = cv.resize(warped, (w, h), interpolation=cv.INTER_AREA)
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    panel[y:y+h, x:x+w] = image
    orange = (0, 145, 245)
    for i in range(layout.cols + 1):
        px = x + min(i * cell, w - 1)
        cv.line(panel, (px, y), (px, y+h-1), orange, 1, cv.LINE_AA)
    for i in range(layout.rows + 1):
        py = y + min(i * cell, h - 1)
        cv.line(panel, (x, py), (x+w-1, py), orange, 1, cv.LINE_AA)

    def curve(profile):
        return np.rint(36 * profile.astype(float) / max(profile.max(), 1))

    top = np.column_stack((np.linspace(x, x+w-1, len(layout.col_profile)),
                           y - 5 - curve(layout.col_profile)))
    left = np.column_stack((x - 5 - curve(layout.row_profile),
                            np.linspace(y, y+h-1, len(layout.row_profile))))
    cv.polylines(panel, [top.astype(np.int32), left.astype(np.int32)], False,
                 (145, 235, 185), 1, cv.LINE_AA)
    return panel
