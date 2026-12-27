"""Cold-start reading and continuous pose tests. Run python -m T4_4.measure."""

from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch.live import LOCK_FRAMES, VOTE_FRAMES, LiveSession, State
from ar_wordsearch.perspective import cell_span
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import letter_rows
from ar_wordsearch.video import detection_copy
from T3_3.measure import write_table
from T3_4.measure import reference_paths


OUT = Path(__file__).resolve().parent
APP = OUT.parent
PRINT = APP / "Print_Tests" / "example_3"
WORDS = PRINT / "words.txt"
SIZE = (1280, 720)
FOCAL = 900.0
N = 12
BASE = 36
# Inner edges of the printed frame in example_3.png at 2480 x 3508.
SOURCE = np.float32([[199.5, 499.5], [2279.5, 499.5], [2279.5, 2579.5], [199.5, 2579.5]])


def project(cell=BASE, roll=0, yaw=0, pitch=0):
    """Pinhole projection. Rotate the plane about its centre at constant depth."""
    corners = np.float64([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * (N/2)
    rx, ry, rz = [cv.Rodrigues(np.deg2rad(angle) * axis)[0]
                  for angle, axis in zip((pitch, yaw, roll), np.eye(3))]
    camera = corners @ (rz @ ry @ rx).T
    camera[:, 2] += FOCAL / cell
    xy = FOCAL * camera[:, :2] / camera[:, 2:]
    return np.float32(xy + (np.array(SIZE)-1)/2)


def render(sheet, corners):
    # Supersample by two before downsampling to camera resolution.
    transform = cv.getPerspectiveTransform(SOURCE, (corners + 0.5)*2 - 0.5)
    large = cv.warpPerspective(sheet, transform, (2*SIZE[0], 2*SIZE[1]), borderValue=180)
    return cv.resize(large, SIZE, interpolation=cv.INTER_AREA)


def noisy_frame(gray, rng):
    noise = rng.normal(0, 2, gray.shape).astype(np.float32)
    return cv.cvtColor(cv.add(gray, noise, dtype=cv.CV_8U), cv.COLOR_GRAY2BGR)


def cases():
    yield "base", 0, project()
    for angle in range(15, 360, 15):
        yield "roll", angle, project(roll=angle)
    for px in (48, 44, 40, 34, 32, 30, 28, 26, 24, 22, 20, 19, 18, 17, 16, 14, 12, 10):
        yield "cell", px, project(cell=px)
    for axis in ("yaw", "pitch"):
        for angle in range(5, 76, 5):
            yield axis, angle, project(**{axis: angle})


def assess(session, expected, ref, truth):
    """Independently verify physical orientation, letter values and complete paths."""
    answer = session.solution
    row = dict(correction_cw="", angle_ok=0, letters_ok="", exact_paths=0,
               check_paths=0, false_paths=0, all_paths=0, perfect=0)
    if answer is None:
        return row
    start = np.linalg.norm(expected - session.result.corners[0], axis=1).argmin()
    angle_ok = not answer.ambiguous and answer.view.clockwise == 90 * start
    actual = np.array([list(line) for line in letter_rows(answer)])
    letters_ok = int(np.sum(actual == ref)) if actual.shape == ref.shape and angle_ok else 0
    exact, check, false = set(), set(), set()
    for result in answer.results:
        for match in result.matches:
            key = result.word, match.cells
            if not angle_ok or key not in truth:
                false.add(key)
            elif result.status == "exact":
                exact.add(key)
            else:
                check.add(key)
    all_paths = (exact | check) == truth and not false
    row.update(correction_cw=answer.view.clockwise, angle_ok=int(angle_ok), letters_ok=letters_ok,
               exact_paths=len(exact), check_paths=len(check), false_paths=len(false),
               all_paths=int(all_paths), perfect=int(all_paths and letters_ok == ref.size))
    return row


def acquire(gray):
    """Fresh session at every pose. Never carry over a solution from a larger grid."""
    session = LiveSession(WORDS)
    rng = np.random.default_rng(42)
    for _ in range(LOCK_FRAMES + VOTE_FRAMES + 4):
        frame = noisy_frame(gray, rng)
        session.step(frame, detection_copy(frame))
        if session.state is State.TRACK:
            break
    return session


def follow(sheet):
    """Stop each sequence at the first lost pose or error over half a cell."""
    cv.setRNGSeed(42)
    rows = []
    for axis, values in (("roll", range(3, 361, 3)), ("yaw", range(2, 81, 2)),
                         ("pitch", range(2, 81, 2)), ("cell", range(35, 9, -1)),
                         ("cell", range(37, 55))):
        rng = np.random.default_rng(43)
        session = acquire(render(sheet, project()))
        if session.state is not State.TRACK:
            raise RuntimeError("The initial frontal grid was not acquired.")
        initial = session.result.corners.copy()
        for value in values:
            corners = project(**{axis: value})
            frame = noisy_frame(render(sheet, corners), rng)
            session.step(frame, detection_copy(frame))
            minimum, _ = cell_span(corners, N, N)
            error = None
            if session.state is State.TRACK:
                transform = cv.getPerspectiveTransform(project(), corners)
                expected = cv.perspectiveTransform(initial[None], transform)[0]
                error = float(np.linalg.norm(session.result.corners - expected, axis=1).max())
            passed = error is not None and error < minimum/2
            reason = session.note if error is None else ("" if passed else "Corner error")
            rows.append(dict(axis=axis, value=value, min_px=round(minimum, 2),
                             max_error_px="" if error is None else round(error, 3),
                             passed=int(passed), reason=reason))
            if not passed:
                break
        print("tracking", rows[-1], flush=True)
    return rows


def main():
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(42)
    sheet = cv.imdecode(np.fromfile(PRINT / "example_3.png", np.uint8), cv.IMREAD_GRAYSCALE)
    blocks = (APP / "T3_2/reference_grids.txt").read_text(encoding="ascii").strip().split("\n\n")
    ref = np.array([list(line) for line in blocks[2].splitlines()])
    truth = reference_paths(ref, load_words(WORDS))
    rows = []
    for axis, value, corners in cases():
        small, large = cell_span(corners, N, N)
        session = acquire(render(sheet, corners))
        row = dict(axis=axis, value=value, min_px=round(small, 2), max_px=round(large, 2),
                   state=session.state.value, frames=session.frames,
                   reason="" if session.solution else session.note)
        row.update(assess(session, corners, ref, truth))
        rows.append(row)
        print(axis, value, row["letters_ok"], row["exact_paths"], row["check_paths"],
              row["reason"], flush=True)
    write_table(OUT / "reading.csv", rows)
    write_table(OUT / "tracking.csv", follow(sheet))


if __name__ == "__main__":
    main()
