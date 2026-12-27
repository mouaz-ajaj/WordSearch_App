"""T2.2: geometry in unmirrored, full-resolution camera coordinates."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class RectifiedGrid:
    corners: np.ndarray      # Full image, in destination order
    warped: np.ndarray       # No annotation or mirror
    H: np.ndarray            # Camera -> rectified grid
    H_inv: np.ndarray        # Rectified grid -> camera


def cell_span(corners, rows, cols):
    """Shortest and longest projected cell sides in original camera pixels."""
    lattice = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]])
    transform = cv.getPerspectiveTransform(lattice, np.float32(corners))
    points = np.indices((rows+1, cols+1))[::-1].transpose(1, 2, 0)
    projected = cv.perspectiveTransform(np.ascontiguousarray(points, np.float32), transform)
    lengths = [np.linalg.norm(np.diff(projected, axis=i), axis=2) for i in (0, 1)]
    return float(min(a.min() for a in lengths)), float(max(a.max() for a in lengths))


def valid_cycle(points):
    """With y increasing downwards, positive turns are clockwise."""
    edges = np.roll(points, -1, axis=0) - points
    following = np.roll(edges, -1, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    return lengths.min() >= 8 and np.all(cross > 0.05 * lengths * np.roll(lengths, -1))


def order_corners(quad, previous=None):
    """Use TL, TR, BR, BL initially. Keep the same physical start for small rotations."""
    points = np.asarray(quad, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return None
    offset = points - points.mean(axis=0)
    cycle = points[np.argsort(np.arctan2(offset[:, 1], offset[:, 0]))]
    if not valid_cycle(cycle):
        return None
    # Use x+y only to choose the start. Break diamond ties by y and then x.
    x, y = cycle.T
    first = np.lexsort((x, y, x + y))[0]
    ordered = np.roll(cycle, -first, axis=0)
    if previous is not None:
        # Compare cyclic shifts only. Reversing the order would mirror the letters.
        choices = np.stack([np.roll(ordered, -k, axis=0) for k in range(4)])
        error = np.linalg.norm(choices - previous, axis=2)
        best = np.argmin(np.mean(error**2, axis=1))
        side = np.linalg.norm(ordered - np.roll(ordered, 1, axis=0), axis=1).mean()
        if error[best].max() < 0.55 * side:
            ordered = choices[best]
    return ordered.astype(np.float32)


def refine_corners(gray, ordered):
    """Fit the intersection of local edges using Sobel gradients on the original."""
    h, w = gray.shape
    sides = np.linalg.norm(ordered - np.roll(ordered, 1, axis=0), axis=1)
    r = int(np.clip(round(0.016 * sides.min()), 4, 14))
    dy, dx = np.mgrid[-r:r+1, -r:r+1]
    offsets = np.column_stack((dx.ravel(), dy.ravel()))
    weights = np.exp(-(dx**2 + dy**2) / r**2).reshape(-1, 1)
    refined = ordered.astype(np.float32).copy()
    for i, point in enumerate(ordered):
        x, y = np.rint(point).astype(int)
        # Leave a one-pixel margin for Sobel. Keep the estimate at image boundaries.
        if x <= r or y <= r or x+r+1 >= w or y+r+1 >= h:
            continue
        patch = gray[y-r-1:y+r+2, x-r-1:x+r+2]
        gx = cv.Sobel(patch, cv.CV_64F, 1, 0)[1:-1, 1:-1]
        gy = cv.Sobel(patch, cv.CV_64F, 0, 1)[1:-1, 1:-1]
        gradients = np.column_stack((gx.ravel(), gy.ravel()))
        # Each edge pixel p votes for a corner q on its tangent: grad(p) . (q-p) = 0.
        system = gradients.T @ (weights * gradients)
        if np.linalg.det(system) <= 0.01 * np.trace(system)**2:
            continue  # A flat patch or one edge alone cannot locate a corner.
        rhs = gradients.T @ (weights[:, 0] * np.sum(gradients * offsets, axis=1))
        candidate = np.array([x, y]) + np.linalg.solve(system, rhs)
        if np.linalg.norm(candidate - point) <= 0.8 * r:
            refined[i] = candidate
    return refined if valid_cycle(refined) else ordered.copy()


def rectify_grid(frame, quad, previous=None, size=(640, 640)):
    """Build a temporary rectangular view. T2.3 will choose the final cell scale."""
    if quad is None:
        return None
    ordered = order_corners(quad, previous)
    if ordered is None:
        return None
    height, width = frame.shape[:2]
    if (ordered < 0).any() or (ordered > [width-1, height-1]).any():
        return None
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners = refine_corners(gray, ordered)
    return warp_from_corners(frame, corners, size)


def warp_from_corners(frame, corners, size):
    """Apply an ordered, refined quad at the requested (width, height)."""
    out_w, out_h = size
    if min(size) < 2:
        raise ValueError("Both warp dimensions must be at least two pixels.")
    destination = np.float32([[0, 0], [out_w-1, 0], [out_w-1, out_h-1], [0, out_h-1]])
    H = cv.getPerspectiveTransform(corners, destination)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(H_inv).all():
        return None
    warped = cv.warpPerspective(frame, H, size, flags=cv.INTER_LINEAR)
    return RectifiedGrid(corners, warped, H, H_inv)
