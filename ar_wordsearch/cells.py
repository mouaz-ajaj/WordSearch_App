"""T2.4. Keys are (row, col). Pixel coordinates are (x, y)."""

from dataclasses import asdict, dataclass
import json

import cv2 as cv
import numpy as np


# Positive row offsets go down the rectified page.
DIRECTIONS = {"N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
              "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1)}


@dataclass
class Cell:
    row: int
    col: int
    bounds: tuple  # x0, y0, x1, y1 for warped[y0:y1, x0:x1]
    grid_center: tuple
    image_center: tuple
    neighbors: dict  # direction -> (row, col), only inside the grid


def build_cell_map(result, layout):
    """Use only the final warp and its matching inverse, before any display flip."""
    if result is None or layout is None:
        return {}
    rows, cols = layout.rows, layout.cols
    if result.warped.shape[1::-1] != layout.size:
        raise ValueError("Expected the final square-cell warp.")
    step = layout.size[0] // cols
    # Pixel centers in a 40 px cell run from 0 through 39, averaging 19.5.
    centers = np.array([[(c + 0.5) * step - 0.5, (r + 0.5) * step - 0.5]
                        for r in range(rows) for c in range(cols)], dtype=np.float64)
    projected = cv.perspectiveTransform(centers[None], result.H_inv)[0]
    cells = {}
    for i, (grid_xy, image_xy) in enumerate(zip(centers.tolist(), projected.tolist())):
        r, c = divmod(i, cols)
        bounds = (c * step, r * step, (c + 1) * step, (r + 1) * step)
        neighbors = {}
        for direction, (dr, dc) in DIRECTIONS.items():
            if 0 <= r + dr < rows and 0 <= c + dc < cols:
                neighbors[direction] = (r + dr, c + dc)
        cells[r, c] = Cell(r, c, bounds, tuple(grid_xy), tuple(image_xy), neighbors)
    return cells


def save_cells(path, cells, layout, readings=None, solution=None):
    data = dict(rows=layout.rows, cols=layout.cols, index_base=0,
                neighbor_order="row, col", center_order="x, y",
                bounds_order="x0, y0, x1 exclusive, y1 exclusive",
                image_space="original input before preview mirroring",
                cells=[asdict(cell) for cell in cells.values()])
    if solution is not None:
        data["solution"] = solution
    if readings is not None:
        for cell in data["cells"]:
            cell["reading"] = asdict(readings[cell["row"], cell["col"]])
    with open(path, "w", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)


def draw_centers(display, cells, selected, original_size, mirror=False, camera=False):
    """Mark centers on a resized display copy, returning no changes to source data."""
    h, w = display.shape[:2]
    scale = np.array([w, h]) / original_size
    points = np.array([v.image_center if camera else v.grid_center for v in cells.values()])
    points = (points + 0.5) * scale - 0.5
    if mirror:
        points[:, 0] = w - 1 - points[:, 0]
    points = dict(zip(cells, np.rint(points).astype(np.int32).tolist()))
    focus = points[selected]
    nearby = [points[key] for key in cells[selected].neighbors.values()]
    spacing = np.linalg.norm(np.subtract(nearby, focus), axis=1).min()
    radius = max(3, round(spacing * 0.39))
    for point in points.values():
        cv.circle(display, point, 2, (45, 165, 45), -1, cv.LINE_AA)
    for point in nearby:
        cv.circle(display, point, radius, (215, 143, 0), 2, cv.LINE_AA)
        cv.circle(display, point, 2, (215, 143, 0), -1, cv.LINE_AA)
    cv.circle(display, focus, radius, (0, 101, 250), 3, cv.LINE_AA)
    cv.circle(display, focus, 3, (0, 101, 250), -1, cv.LINE_AA)


def cell_panel(warped, cells, selected, side=512):
    panel = np.full((side, side, 3), (38, 29, 20), dtype=np.uint8)
    h, w = warped.shape[:2]
    scale = (side - 8) / max(h, w)
    width, height = round(w * scale), round(h * scale)
    x, y = (side - width) // 2, (side - height) // 2
    view = cv.resize(warped, (width, height), interpolation=cv.INTER_AREA)
    draw_centers(view, cells, selected, (w, h))
    panel[y:y+height, x:x+width] = view
    return panel
