"""T4.2: track the original grid with Lab 6 ORB matches and a robust homography."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

if __package__:
    from .perspective import valid_cycle
else:
    from perspective import valid_cycle


MIN_INLIERS = 12
MIN_RATIO = 0.35
MIN_COVERAGE = 0.12  # Fraction of the grid spanned by the inlier convex hull.
RANSAC_PX = 3.0
MAX_RMS_PX = 2.0


def normalize_light(gray):
    """Estimate the local paper level before retrying LK across moving shadows."""
    paper = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return cv.divide(gray, np.maximum(paper, 24), scale=230)


@dataclass
class Pose:
    corners: np.ndarray
    points: np.ndarray
    matches: int
    rms: float
    method: str = "ORB"


def estimate_pose(source, target, corners, frame_shape, scale=1.0):
    """Return a validated pose or a reason to restart full detection."""
    if len(source) < MIN_INLIERS:
        return None, "Too few ORB matches"
    # Thresholds refer to feature-image pixels. Coordinates and the reported
    # RMS remain in the original camera's pixels, including on large inputs.
    H, mask = cv.findHomography(source, target, cv.RANSAC, RANSAC_PX / scale, maxIters=1000)
    if H is None or mask is None or not np.isfinite(H).all():
        return None, "No reliable homography"
    keep = mask.ravel().astype(bool)
    if keep.sum() < MIN_INLIERS or keep.mean() < MIN_RATIO:
        return None, "Too few RANSAC inliers"

    # Repeated letters can agree within a tiny region yet move distant corners
    # arbitrarily. Check spatial support as well as the number of matches.
    src, dst = source[keep], target[keep]
    if cv.contourArea(cv.convexHull(src)) < MIN_COVERAGE * cv.contourArea(corners):
        return None, "Inliers too concentrated"
    projected = cv.perspectiveTransform(src[None], H)[0]
    rms = float(np.sqrt(np.mean(np.sum((projected - dst)**2, axis=1))))
    if not np.isfinite(rms) or rms * scale > MAX_RMS_PX:
        return None, "High reprojection error"

    # Preserve physical corner identities, even through a quarter turn.
    moved = cv.perspectiveTransform(corners[None], H)[0]
    h, w = frame_shape[:2]
    if (not np.isfinite(moved).all() or not valid_cycle(moved)
            or (moved < 0).any() or (moved > [w-1, h-1]).any()):
        return None, "Invalid or clipped grid"
    if cv.contourArea(cv.convexHull(dst)) < MIN_COVERAGE * cv.contourArea(moved):
        return None, "Insufficient grid coverage"
    return Pose(moved, dst, len(source), rms), None


class GridTracker:
    """Match every frame to one fixed reference to avoid accumulating drift."""

    def __init__(self, frame, corners):
        # A single letter repeats many times. Include its neighbours in the
        # descriptor, with fine pyramid steps for moderate changes of scale.
        self.orb = cv.ORB_create(nfeatures=900, scaleFactor=1.15, nlevels=7,
                                 patchSize=71, edgeThreshold=36, fastThreshold=10)
        self.matcher = cv.BFMatcher(cv.NORM_HAMMING)
        self.corners = corners.copy()
        self.scale = min(1.0, 520 / max(np.ptp(corners, axis=0)))
        self.points, self.descriptors = self._features(frame, corners, reference=True)
        self.flow_scale = min(1.0, 960 / max(frame.shape[:2]))
        self.reference_gray = self._gray(frame)
        self.normalized_gray = None
        self.anchors = self.points[::max(1, len(self.points) // 120)]

    def _gray(self, frame):
        if self.flow_scale < 1:
            frame = cv.resize(frame, None, fx=self.flow_scale, fy=self.flow_scale,
                              interpolation=cv.INTER_LINEAR)
        return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    def _nearby_pose(self, frame, previous, normalize=False):
        """Refine the previous pose against fixed ORB anchors for small hand motion."""
        scale = self.flow_scale
        start = (self.anchors + 0.5) * scale - 0.5
        gray = self._gray(frame)
        reference = self.reference_gray
        if normalize:
            if self.normalized_gray is None:
                self.normalized_gray = normalize_light(reference)
            reference = self.normalized_gray
            gray = normalize_light(gray)
        delta = (previous - self.corners) * scale
        correction = None
        if np.ptp(delta, axis=0).max() > 4:
            # LK compares local patches. Undo the last rotation, scale and tilt
            # so that matching patches have similar shapes, not just centres.
            src = (self.corners + 0.5) * scale - 0.5
            correction = cv.getPerspectiveTransform(src, src + delta)
            gray = cv.warpPerspective(gray, correction, gray.shape[::-1],
                                      flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
            initial = start.copy()
        else:
            initial = start + delta.mean(axis=0)
        points, ok, error = cv.calcOpticalFlowPyrLK(
            reference, gray, start, initial,
            winSize=(19, 19), maxLevel=1, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
        keep = (ok.ravel() != 0) & (error.ravel() < 18)
        if keep.sum() < max(MIN_INLIERS, len(start) * 0.5):
            return None
        target = points[keep]
        if correction is not None:
            target = cv.perspectiveTransform(target[None], correction)[0]
        target = (target + 0.5) / scale - 0.5
        pose, _ = estimate_pose(self.anchors[keep], target, self.corners, frame.shape, scale)
        if pose is not None and np.linalg.norm(pose.corners - previous, axis=1).max() * scale < 18:
            pose.method = "LK light" if normalize else "LK"
            return pose
        return None

    def _features(self, frame, corners, reference=False, normalize=False):
        # Use the last pose only for the search window, never as a new template.
        x, y, w, h = cv.boundingRect(corners)
        pad = max(96, max(w, h) // 2)
        x0, y0 = max(0, x-pad), max(0, y-pad)
        crop = frame[y0:y+h+pad, x0:x+w+pad]
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        if self.scale < 1:
            gray = cv.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA)
        if normalize:
            gray = normalize_light(gray)
        origin = np.float32([x0, y0])
        mask = None
        if reference:
            mask = np.zeros_like(gray)
            bounds = (corners - origin + 0.5) * self.scale - 0.5
            cv.fillConvexPoly(mask, np.rint(bounds).astype(np.int32), 255)
        keys, descriptors = self.orb.detectAndCompute(gray, mask)
        points = np.float32([key.pt for key in keys]).reshape(-1, 2)
        points = (points + 0.5) / self.scale - 0.5 + origin
        return points, descriptors

    def update(self, frame, previous):
        if len(self.points) < MIN_INLIERS:
            return None, "Too few reference features"
        pose = self._nearby_pose(frame, previous)
        if pose is None:
            pose = self._nearby_pose(frame, previous, normalize=True)
        if pose is not None:
            return pose, None
        pose, reason = self._match(frame, previous)
        if pose is None:
            # Under a large shadow, raw ORB matches can cluster on the lit side.
            # Retry with corrected brightness and the same geometric checks.
            pose, reason = self._match(frame, previous, normalize=True)
        return pose, reason

    def _match(self, frame, previous, normalize=False):
        points, descriptors = self._features(frame, previous, normalize=normalize)
        if len(points) < MIN_INLIERS:
            return None, "Too few scene features"
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        # Lab 6 ratio test, then let each scene point support at most one match.
        unique = {}
        for first, second in pairs:
            if first.distance >= 0.75 * second.distance:
                continue
            old = unique.get(first.trainIdx)
            if old is None or first.distance < old.distance:
                unique[first.trainIdx] = first
        src = self.points[[m.queryIdx for m in unique.values()]]
        dst = points[list(unique)]
        pose, reason = estimate_pose(src, dst, self.corners, frame.shape, self.scale)
        if pose is not None and normalize:
            pose.method = "ORB light"
        return pose, reason
