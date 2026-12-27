"""T2.1 and T2.5: locate a letter grid, or reject the current frame."""

from dataclasses import dataclass
from typing import Optional

import cv2 as cv
import numpy as np


PATCH = 224                    # Only for scoring. No cell size is assumed.
MIN_SCORE = 0.27
MIN_AREA_RATIO = 0.015
MIN_COUNT, MAX_COUNT = 8, 16
MIN_COVERAGE = 0.80
MIN_VARIATION = 0.06


def opposite_points(points, a, c):
    """Find contour points farthest on opposite sides of the line a--c."""
    dx, dy = c - a
    side = dx * (points[:, 1] - a[1]) - dy * (points[:, 0] - a[0])
    return points[side.argmax()], points[side.argmin()]


def convex_quad(contour):
    """Estimate four vertices, keeping them cyclic but without choosing a first corner."""
    points = contour.reshape(-1, 2).astype(np.float32)
    if len(points) < 4:
        return None

    def farthest(center):
        return points[np.sum((points - center) ** 2, axis=1).argmax()]

    # A first long diagonal may actually be a side under strong perspective.
    # Alternate the diagonals so each pair spans the opposite pair.
    a = farthest(points.mean(axis=0))
    c = farthest(a)
    b, d = opposite_points(points, a, c)
    c, a = opposite_points(points, b, d)
    b, d = opposite_points(points, a, c)
    quad = np.float32([a, b, c, d])

    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < 24 or lengths.max() > 4 * lengths.min():
        return None
    # A convex polygon turns in the same direction at all four vertices.
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not (np.all(turns > 0) or np.all(turns < 0)):
        return None
    return quad


def ink_mask(gray, offset):
    return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv.THRESH_BINARY_INV, 31, offset)


def candidates(gray, offset):
    ink = ink_mask(gray, offset)
    # Keep nested contours. The paper and the grid may both have a black outline.
    contours, _ = cv.findContours(ink, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    min_area = gray.size * MIN_AREA_RATIO
    for contour in contours:
        # A thin, partly hidden frame can have very little contour area.
        if len(contour) < 4 or cv.contourArea(contour) < 40:
            continue
        width, height = np.ptp(contour[:, 0], axis=0)
        if width * height < min_area:
            continue
        quad = convex_quad(contour)
        if quad is not None and cv.contourArea(quad) >= min_area:
            yield quad


def remove_grid_lines(ink):
    """Remove long printed rules from the measurement mask, never from the photo."""
    h, w = ink.shape
    horizontal = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((1, max(3, w//MIN_COUNT)), np.uint8))
    vertical = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((max(3, h//MIN_COUNT), 1), np.uint8))
    lines = cv.bitwise_or(horizontal, vertical)
    if not cv.countNonZero(lines):
        return ink
    return cv.subtract(ink, cv.dilate(lines, np.ones((3, 3), np.uint8)))


def _axis_span(centers, sizes, length):
    """Fit equally spaced letter bands, then extend by half a cell at each end."""
    values = np.sort(centers)
    # Use glyph size, not the width of the surrounding paper, to separate bands.
    gap = max(2, 0.6 * np.median(sizes))
    groups = np.split(values, np.flatnonzero(np.diff(values) > gap) + 1)
    bands = [np.median(g) for g in groups if len(g) >= MIN_COUNT // 2]
    if not MIN_COUNT <= len(bands) <= MAX_COUNT:
        return None
    index = np.arange(len(bands))
    pitch, first = np.polyfit(index, bands, 1)
    if pitch < 5 or np.max(np.abs(bands - (first + pitch * index))) > 0.2 * pitch:
        return None
    # Assign every component to the nearest band to check 2-D occupancy below.
    positions = (centers - first) / pitch
    slots = np.rint(positions).astype(int)
    valid = (slots >= 0) & (slots < len(bands)) & (np.abs(positions - slots) < 0.3)
    # Coordinates are in pixel-edge units. Keep the original span for tiny offsets.
    start = max(0, round(first - pitch / 2))
    stop = min(length, round(first + pitch * (len(bands) - 0.5)))
    if max(start, length - stop) < 0.16 * pitch:
        start, stop = 0, length
    return start, stop, len(bands), slots, valid


def letter_bounds(ink):
    """Find extra blank margins only when marks form a well-supported lattice."""
    h, w = ink.shape
    stats = cv.connectedComponentsWithStats(ink)[2][1:]
    widths, heights, areas = stats[:, 2:].T
    keep = ((areas >= max(4, ink.size * 0.01 / MAX_COUNT**2))
            & (widths < w / MIN_COUNT) & (heights < h / MIN_COUNT))
    if np.count_nonzero(keep) < MIN_COVERAGE * MIN_COUNT**2:
        return None
    x, y, widths, heights, _ = stats[keep].T
    horizontal = _axis_span(x + widths / 2, widths, w)
    vertical = _axis_span(y + heights / 2, heights, h)
    if horizontal is None or vertical is None:
        return None
    x0, x1, cols, c, valid_x = horizontal
    y0, y1, rows, r, valid_y = vertical
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return None
    occupied = np.unique((r * cols + c)[valid_x & valid_y]).size
    if occupied < MIN_COVERAGE * rows * cols:
        return None
    # On noisy frames, fragments of the same glyph can bias a small adjustment.
    # Keep the original frame unless at least half a cell of space is unused.
    padding = max((w - x1 + x0) * cols / (x1 - x0), (h - y1 + y0) * rows / (y1 - y0))
    if padding < 0.5 and occupied < 0.95 * len(x):
        return None
    return x0, y0, x1, y1


def projection_evidence(ink):
    """Project onto x. Passing ink.T instead projects onto y."""
    # Each strip supplies a profile. Summing magnitudes tolerates small local shifts.
    profiles = np.array([strip.sum(axis=0) for strip in np.array_split(ink, 4)])
    profile = profiles.sum(axis=0)
    # The paper outline can enclose a smaller lattice surrounded by blank margins.
    # A real grid should contain letters in both outer bands of this axis.
    edge = len(profile) // MIN_COUNT
    if min(profile[:edge].sum(), profile[-edge:].sum()) < 0.025 * profile.sum():
        return profile, np.zeros(MAX_COUNT - MIN_COUNT + 1)
    spectrum = np.abs(np.fft.fft(profiles, axis=1))
    repeats = spectrum[:, MIN_COUNT:MAX_COUNT + 1].sum(axis=0)
    return profile, repeats / max(profile.sum(), 1)


@dataclass
class Evidence:
    reason: Optional[str]  # No rejection reason means the candidate passed.
    score: float = 0.0
    coverage: Optional[float] = None
    variation: Optional[float] = None
    ruled_cells: int = 0


def cell_evidence(ink, rows, cols, score):
    """Measure approximate cells on the small patch, without reading any letters."""
    # INTER_AREA averages the ink over each proposed cell, including fractional edges.
    density = cv.resize(ink.astype(np.float32), (cols, rows), interpolation=cv.INTER_AREA) / 255
    occupied = (density >= 0.025) & (density <= 0.40)
    coverage = float(occupied.mean())
    if coverage < MIN_COVERAGE:
        return Evidence("Too many empty or dense cells", score, coverage)
    # Identical dots or tiles may be more periodic than letters. Compare only
    # occupied cells so that a few missing dots cannot dominate the variation.
    values = density[occupied]
    variation = float(values.std() / values.mean())
    reason = "Uniform marks" if variation < MIN_VARIATION else None
    return Evidence(reason, score, coverage, variation)


def _evaluate_ink(ink, ruled):
    if not 0.035 <= ink.mean() / 255 <= 0.40:
        return Evidence("Too little or too much ink")
    # Empty ruled boxes can also repeat. Require several separate ink marks.
    # External ink outlines have negative signed area, holes have positive area.
    marks, _ = cv.findContours(ink, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    count = sum(-500 < cv.contourArea(mark, oriented=True) < -4 for mark in marks)
    if count < 32:
        return Evidence("Too few separate marks")
    # One direction alone would also accept ruled paper.
    row_scores = projection_evidence(ink.T)[1]
    col_scores = projection_evidence(ink)[1]
    score = float(min(row_scores.max(), col_scores.max()))
    if score < MIN_SCORE:
        return Evidence("Weak row or column pattern", score)
    rows = MIN_COUNT + int(row_scores.argmax())
    cols = MIN_COUNT + int(col_scores.argmax())
    evidence = cell_evidence(ink, rows, cols, score)
    if ruled and evidence.reason is None:
        evidence.ruled_cells = round(evidence.coverage * rows * cols)
    return evidence


def evaluate_candidate(gray, quad):
    # Temporary normalization only. Full-resolution rectification belongs to T2.2.
    last = PATCH - 1
    square = np.float32([[0, 0], [0, last], [last, last], [last, 0]])
    transform = cv.getPerspectiveTransform(quad, square)
    patch = cv.warpPerspective(gray, transform, (PATCH, PATCH))
    ink = ink_mask(patch, 7)
    ink[:5] = ink[-5:] = 0
    ink[:, :5] = ink[:, -5:] = 0
    cleaned = remove_grid_lines(ink)
    ruled = cv.countNonZero(ink) - cv.countNonZero(cleaned) > 0.05 * ink.size
    evidence = _evaluate_ink(cleaned, ruled)
    # Wide margins can hide the repeat peak even before T2.3. Never promote
    # the outer paper outline when it contains another complete grid frame.
    if evidence.reason is None:
        return evidence
    bounds = letter_bounds(cleaned)
    if bounds is None:
        return evidence
    contours, _ = cv.findContours(ink, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    # An uninterrupted white interior encloses another frame. A set of
    # adjacent ruled cells, by contrast, contains many small holes.
    if any(cv.contourArea(c, oriented=True) > 0.1 * ink.size for c in contours):
        return evidence
    x0, y0, x1, y1 = bounds
    retry = _evaluate_ink(cleaned[y0:y1, x0:x1], ruled)
    return retry if retry.reason is None else evidence


def _prefer(candidate, previous):
    # Internal rules can form a second, very regular rectangle missing the
    # outermost letters. Prefer the complete ruled grid over that sub-grid.
    if candidate.ruled_cells and previous.ruled_cells:
        if abs(candidate.ruled_cells - previous.ruled_cells) >= MIN_COUNT:
            return candidate.ruled_cells > previous.ruled_cells
    return candidate.score > previous.score


def find_grid_frame(small, full_shape, diagnostics=None):
    """Return (quad or None, regularity, candidates tested). Optionally explain why."""
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    best, tested = None, 0
    evidence = Evidence("No grid outline")
    # Retry with a lower offset for faint borders if the first pass is weak.
    for offset in (11, 7):
        for quad in candidates(gray, offset):
            tested += 1
            candidate = evaluate_candidate(gray, quad)
            if candidate.reason is None:
                if best is None or _prefer(candidate, evidence):
                    best, evidence = quad, candidate
            elif best is None and candidate.score >= evidence.score:
                evidence = candidate
        if best is not None and evidence.score >= 0.45:
            break
    if diagnostics is not None:
        diagnostics.update(vars(evidence))
    if best is None:
        return None, evidence.score, tested

    # Map pixel centers back using both actual ratios, including odd frame sizes.
    h, w = full_shape[:2]
    scale = np.float32([w / gray.shape[1], h / gray.shape[0]])
    return (best + 0.5) * scale - 0.5, evidence.score, tested


def draw_grid_frame(frame, quad):
    view = frame.copy()
    if quad is not None:
        points = np.rint(quad).astype(np.int32)
        width = max(2, min(frame.shape[:2]) // 240)
        cv.polylines(view, [points], True, (30, 220, 70), width, cv.LINE_AA)
        for point in points:
            cv.circle(view, tuple(point), width * 2, (0, 180, 255), -1, cv.LINE_AA)
    return view
