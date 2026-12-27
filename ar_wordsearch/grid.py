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


def evaluate_candidate(gray, quad):
    # Temporary normalization only. Full-resolution rectification belongs to T2.2.
    last = PATCH - 1
    square = np.float32([[0, 0], [0, last], [last, last], [last, 0]])
    transform = cv.getPerspectiveTransform(quad, square)
    patch = cv.warpPerspective(gray, transform, (PATCH, PATCH))
    ink = ink_mask(patch, 7)
    # Do not count the frame as letter strokes.
    ink[:5] = ink[-5:] = 0
    ink[:, :5] = ink[:, -5:] = 0
    ink = remove_grid_lines(ink)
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
    return cell_evidence(ink, rows, cols, score)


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
                if best is None or candidate.score > evidence.score:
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
