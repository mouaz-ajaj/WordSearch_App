"""Recover a complete lattice of closed cells on a curved printed page."""

import cv2 as cv
import numpy as np

if __package__:
    from .grid import MIN_COUNT, MAX_COUNT, MIN_AREA_RATIO, ink_mask, convex_quad, evaluate_candidate
    from .dimensions import CELL_PX, count_dimensions
    from .perspective import order_corners, warp_from_corners
else:
    from grid import MIN_COUNT, MAX_COUNT, MIN_AREA_RATIO, ink_mask, convex_quad, evaluate_candidate
    from dimensions import CELL_PX, count_dimensions
    from perspective import order_corners, warp_from_corners


def links(edges, side):
    """Match a right/bottom edge midpoint to a neighboring left/top midpoint."""
    opposite = (side + 2) % 4
    starts, ends = edges[:, side], edges[:, opposite]
    span = np.linalg.norm(starts - ends, axis=1)
    distances = np.linalg.norm(starts[:, None] - ends[None, :], axis=2)
    return {i: j for i, j in enumerate(distances.argmin(axis=1))
            if distances[i, j] < 0.2 * min(span[i], span[j])}


def chain(start, following):
    line = []
    while start is not None:
        if start in line or len(line) == MAX_COUNT:
            return []
        line.append(start)
        start = following.get(start)
    return line


def lattices(quads):
    edges = (quads + np.roll(quads, -1, axis=1)) / 2
    right, down = links(edges, 1), links(edges, 2)
    starts = set(range(len(quads))) - set(right.values()) - set(down.values())
    for start in sorted(starts):
        rows = [chain(left, right) for left in chain(start, down)]
        if len(rows) < MIN_COUNT or len(rows[0]) < MIN_COUNT:
            continue
        if any(len(row) != len(rows[0]) for row in rows):
            continue
        if any(down.get(a) != b for top, bottom in zip(rows, rows[1:])
               for a, b in zip(top, bottom)):
            continue
        if len({i for row in rows for i in row}) == len(rows) * len(rows[0]):
            yield rows


def rectify_ruled_photo(frame):
    """Fallback only for stills. All subsequent coordinates refer to the mosaic."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    contours, _ = cv.findContours(ink_mask(gray, 11), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        # White cell interiors are holes in the mask of dark printed lines.
        area = cv.contourArea(contour, oriented=True)
        if area < gray.size * MIN_AREA_RATIO / MAX_COUNT**2:
            continue
        quad = convex_quad(contour)
        if quad is not None and 0.85 < area / cv.contourArea(quad) < 1.18:
            ordered = order_corners(quad)
            if ordered is not None:
                boxes.append(ordered)
    # Bound pairwise comparisons on photos with dense background textures.
    if not MIN_COUNT**2 <= len(boxes) <= 2 * MAX_COUNT**2:
        return None, None

    size = CELL_PX, CELL_PX
    for rows in lattices(np.stack(boxes)):
        tiles = [[warp_from_corners(frame, boxes[i], size) for i in row] for row in rows]
        if any(tile is None for row in tiles for tile in row):
            continue
        mosaic = np.vstack([np.hstack([tile.warped for tile in row]) for row in tiles])
        h, w = mosaic.shape[:2]
        outer = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        if evaluate_candidate(cv.cvtColor(mosaic, cv.COLOR_BGR2GRAY), outer).reason:
            continue
        layout = count_dimensions(mosaic)
        if layout and layout.size == (w, h):
            return warp_from_corners(mosaic, outer, layout.size), layout
    return None, None
