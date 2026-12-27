"""Reproduce the 720p ORB experiment with python -m T4_2.measure."""

import csv
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from ar_wordsearch.live import LiveSession, State
from ar_wordsearch.video import detection_copy
from tests.test_live import example_frame, WORDS


def motion(t):
    """A known projective transformation of the entire original camera image."""
    base = np.float32([[420, 100], [860, 100], [860, 530], [420, 530]])
    angle = 24 * np.sin(t)
    rotation = cv.getRotationMatrix2D((640, 315), angle, 1 + 0.10 * np.sin(2*t))
    rotation[:, 2] += [80 * np.sin(t), 22 * (1 - np.cos(t))]
    target = cv.transform(base[None], rotation)[0]
    target[:, 0] += np.float32([1, -1, 1, -1]) * (12 * np.sin(t))
    return cv.getPerspectiveTransform(base, target)


def main():
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(42)
    rng = np.random.default_rng(42)
    original = example_frame()
    session = LiveSession(WORDS)
    rows, times, errors = [], [], []
    reference = None
    for index in range(120):
        static = index < 60
        transform = np.eye(3) if static else motion(2 * np.pi * (index - 59) / 60)
        frame = cv.warpPerspective(original, transform, (1280, 720), borderValue=(180,)*3)
        noise = rng.normal(0, 2, frame.shape[:2]).astype(np.int16)
        frame = cv.add(frame, cv.cvtColor(noise.astype(np.float32), cv.COLOR_GRAY2BGR), dtype=cv.CV_8U)
        start = perf_counter()
        session.step(frame, detection_copy(frame))
        elapsed = 1000 * (perf_counter() - start)
        if session.state is State.TRACK and reference is None and static:
            reference = session.result.corners.copy()
        pose = session.pose
        error = None
        if pose is not None and reference is not None:
            expected = cv.perspectiveTransform(reference[None], transform)[0]
            error = float(np.linalg.norm(pose.corners - expected, axis=1).max())
            if not static:
                errors.append(error)
                times.append(elapsed)
        rows.append(dict(frame=index, scene="static" if static else "motion",
                         state=session.state.value, detections=session.detections, reads=session.reads,
                         matches=pose.matches if pose else 0, inliers=len(pose.points) if pose else 0,
                         rms_px=round(pose.rms, 3) if pose else "",
                         max_corner_error_px=round(error, 3) if error is not None else ""))
    with Path(__file__).with_name("tracking.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    static_detections = rows[59]["detections"]
    print(f"Static: {static_detections}/60 full detections ({static_detections/60:.1%})")
    print(f"Motion: {len(errors)}/60 tracked frames. Voted grids: {session.reads}, searches: {session.searches}")
    if errors:
        print(f"Max corner error (px): median {np.median(errors):.2f}, worst {max(errors):.2f}")
        print(f"Median tracking step: {np.median(times):.2f} ms (no capture or display)")


if __name__ == "__main__":
    main()
