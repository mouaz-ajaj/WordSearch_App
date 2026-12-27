"""T4.1-5: lock, vote on clear frames, solve and track the grid."""

from enum import Enum

import cv2 as cv
import numpy as np

if __package__:
    from .cells import build_cell_map
    from .dimensions import fit_grid
    from .glyphs import extract_glyphs
    from .grid import find_grid_frame
    from .lighting import alternate_glyphs
    from .perspective import cell_span, rectify_grid, warp_from_corners
    from .tracking import GridTracker, MIN_INLIERS
    from .search import load_words
    from .solver import read_orientations, solve
    from .temporal import MIN_SHARPNESS, VOTE_FRAMES, compare_grid, matrix_key, sharpness, vote_views
else:
    from cells import build_cell_map
    from dimensions import fit_grid
    from glyphs import extract_glyphs
    from grid import find_grid_frame
    from lighting import alternate_glyphs
    from perspective import cell_span, rectify_grid, warp_from_corners
    from tracking import GridTracker, MIN_INLIERS
    from search import load_words
    from solver import read_orientations, solve
    from temporal import MIN_SHARPNESS, VOTE_FRAMES, compare_grid, matrix_key, sharpness, vote_views


class State(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


LOCK_FRAMES = 3
MAX_LOCK_CHANGE = 0.28  # After compensating for the motion of the grid.
MAX_STEP_CELLS = 0.40
MAX_CHANGE = 0.38  # Mean absolute change in units of local image contrast.


def appearance(warped, layout):
    """Preserve local brightness for per-cell comparison after alignment."""
    small = cv.resize(warped, (16 * layout.cols, 16 * layout.rows), interpolation=cv.INTER_AREA)
    gray = cv.GaussianBlur(cv.cvtColor(small, cv.COLOR_BGR2GRAY), (3, 3), 0)
    return gray.astype(np.float32)


def read_sample(result, layout):
    """Process one detached warp. The worker never writes to the live session."""
    cells = build_cell_map(result, layout)
    glyphs = extract_glyphs(result.warped, cells)
    if sum(g.valid for g in glyphs.values()) < len(cells) / 2:
        return None
    return read_orientations(glyphs, layout, alternate=alternate_glyphs(result.warped, cells))


class LiveSession:
    """One step per new frame. A pause or a redraw must never advance the lock."""

    def __init__(self, path, executor=None):
        # Video uses one worker. Offline measurements can step synchronously.
        self.executor = executor
        self.pending = []
        self.frames = self.detections = self.reads = self.searches = 0
        self._last_key = self._last_solution = None
        self.show_points = False
        self.path = path
        self.words = ()
        self._clear(State.SEARCH, "Show the whole grid")
        try:
            if path is not None:
                self.words = load_words(path)
        except (OSError, ValueError) as error:
            print(error)
        if not self.words:
            self.note = "Check word list (5-10 words), then press R"

    def cancel(self):
        # A running task can finish on its private warp. Drop its future so
        # it cannot publish a result for a different board or word list.
        for future in self.pending:
            future.cancel()
        self.pending.clear()

    def _clear(self, state, note):
        self.cancel()
        self.state, self.note = state, note
        self.result = self.layout = self.reference = self.solution = None
        self.tracker = self.pose = None
        self.frame_shape = None
        self.stable = 0
        self.samples = []
        self.covered = None
        self.focus = self.reference_focus = 0.0

    @property
    def detection_rate(self):
        return self.detections / max(1, self.frames)

    def step(self, frame, small):
        if not self.words:
            return
        self.frames += 1
        if self.state is State.LOST:
            self._clear(State.SEARCH, "Looking for the grid again")
            return
        if self.state is State.SEARCH:
            self.detections += 1
            quad, _, _ = find_grid_frame(small, frame.shape)
            result, layout = fit_grid(frame, rectify_grid(frame, quad))
            if layout is None:
                self.note = "Show the whole grid" if quad is None else "Unclear rows or columns"
                return
            self.focus = sharpness(result.warped)
            if self.focus < MIN_SHARPNESS:
                self.note = "Blur detected - hold still or move closer"
                return
            self.reference_focus = self.focus
            self.tracker = GridTracker(frame, result.corners)
            if len(self.tracker.points) < MIN_INLIERS:
                self._clear(State.SEARCH, "Too few reference features")
                return
            self.result, self.layout = result, layout
            self.frame_shape = frame.shape
            self.reference = appearance(result.warped, layout)
            self.stable = 1
            self.state, self.note = State.LOCK, "Hold the page still"
            return

        if frame.shape != self.frame_shape:
            self._clear(State.LOST, "Frame size changed")
            return
        # Align even before the first vote. Comparing fixed camera pixels made
        # a two-pixel hand movement look like a different page.
        previous = self.result.corners
        self.pose, reason = self.tracker.update(frame, previous)
        if self.pose is None:
            self._clear(State.LOST, reason)
            return
        self.result = warp_from_corners(frame, self.pose.corners, self.layout.size)
        if self.result is None:
            self._clear(State.LOST, "Invalid projection")
            return
        warped = self.result.warped
        current = appearance(warped, self.layout)
        comparison = compare_grid(self.reference, current)
        if comparison is None or comparison[0] > MAX_CHANGE:
            self._clear(State.LOST, "Grid appearance changed")
            return
        change, self.covered = comparison
        if self.state is State.TRACK:
            return
        # Only accept finished work after verifying the current page identity.
        while self.pending and self.pending[0].done():
            self._accept(self.pending.pop(0).result())
            if self.state is not State.READ:
                return
        if len(self.pending) + len(self.samples) >= VOTE_FRAMES:
            self.note = "Reading letters - following the page"
            return
        if self.covered.any():
            self.note = "Uncover the letters to resume voting"
            return
        displacement = np.linalg.norm(self.pose.corners - previous, axis=1).max()
        cell_size = np.sqrt(cv.contourArea(previous) / (self.layout.rows * self.layout.cols))
        self.focus = sharpness(warped)
        blurred = self.focus < max(MIN_SHARPNESS, 0.75 * self.reference_focus)
        if blurred or change > MAX_LOCK_CHANGE or displacement > MAX_STEP_CELLS * cell_size:
            # A transient bad frame is an abstention, not a board replacement.
            self.note = "Blur - waiting for clear frame" if blurred else "Hold the page still"
            if self.state is State.LOCK:
                self.stable = 0
            return
        if self.state is State.LOCK:
            self.stable += 1
            if self.stable >= LOCK_FRAMES:
                self.state, self.note = State.READ, "Voting - keep the page still"
            else:
                self.note = "Hold the page still"
            return
        self.note = "Voting - keep the page still"
        if self.executor is None:
            self._accept(read_sample(self.result, self.layout))
        else:
            self.pending.append(self.executor.submit(read_sample, self.result, self.layout))

    def _accept(self, sample):
        if sample is None:
            self._clear(State.LOST, "Too few readable cells")
            return
        self.samples.append(sample)
        if len(self.samples) < VOTE_FRAMES:
            return
        views = vote_views(self.samples)
        self.samples.clear()
        self.reads += 1
        # A lost pose hides the answer immediately. Only a new, complete vote
        # can unlock the previous result. Changing word lists creates a session.
        key = matrix_key(views)
        if key != self._last_key:
            self._last_solution = solve(views, self.words, self.path.name)
            self._last_key = key
            self.searches += 1
        self.solution = self._last_solution
        self.state, self.note = State.TRACK, "ORB reference ready"


def live_preview(frame, session, fps, paused=False, mirror=False, message=""):
    """Display the current state and cached word results beside a clean live view."""
    bg, white, muted = (38, 29, 20), (245, 245, 245), (196, 185, 170)
    green, amber, red = (145, 235, 185), (60, 198, 255), (100, 145, 255)
    color = {State.LOST: red, State.TRACK: green}.get(session.state, amber)
    view = np.full((720, 1280, 3), bg, np.uint8)
    h, w = frame.shape[:2]
    scale = min(880 / w, 572 / h)
    size = round(w * scale), round(h * scale)
    image = cv.resize(frame, size, interpolation=cv.INTER_AREA)
    if session.result is not None:
        points = (session.result.corners + 0.5) * [size[0]/w, size[1]/h] - 0.5
        cv.polylines(image, [np.rint(points).astype(np.int32)], True, color, 2, cv.LINE_AA)
        if session.show_points and session.pose:
            dots = (session.pose.points + 0.5) * [size[0]/w, size[1]/h] - 0.5
            for point in np.rint(dots).astype(int):
                cv.circle(image, tuple(point), 2, amber, -1, cv.LINE_AA)
    x, y = 18 + (880-size[0])//2, 68 + (572-size[1])//2
    view[y:y+size[1], x:x+size[0]] = cv.flip(image, 1) if mirror else image

    def label(text, x, y, ink=white, size=0.6, thickness=1):
        cv.putText(view, text, (x, y), 0, size, ink, thickness, cv.LINE_AA)

    label("T4.5   /   " + session.state.value, 20, 39, color, 0.86, 2)
    label("PAUSED" if paused else f"{fps:.1f} FPS", 300, 38, white, 0.68)
    note = session.note
    if session.pose and session.state is State.TRACK:
        pose = session.pose
        note = f"{pose.method}   {len(pose.points)}/{pose.matches} inliers     RMS {pose.rms:.2f} px"
        if session.covered is not None and session.covered.any():
            note += f"    Covered ~{session.covered.mean():.0%}"
    label(message or note, 450, 38, muted)
    label("WORD LIST", 929, 92, muted, 0.52)
    name = "No list"
    if session.path:
        name = f"{session.path.parent.name}/{session.path.name}"
        if not name.isascii():
            name = session.path.name if session.path.name.isascii() else "Selected word list"
    label(name[-26:], 929, 124, white, 0.60, 2)
    if session.layout:
        label(f"{session.layout.rows} rows x {session.layout.cols} cols", 929, 158, green)
        low, high = cell_span(session.result.corners, session.layout.rows, session.layout.cols)
        label(f"Smallest cell side   {low:.1f} px", 20, 660, muted, 0.52)
        # Guidance only. A smaller cell can still be readable on a sharp image.
        hint = ""
        if high > 1.8 * low:
            hint = "Face the page toward the camera"
        elif low < 24:
            hint = "Move closer and keep all corners visible"
        if session.solution and any(r.status != "exact" for r in session.solution.results):
            hint = (hint or "Check focus and the word list") + "   /   R to read again"
        if hint:
            label(hint, 300, 660, amber, 0.51)
    if session.state is State.LOCK:
        label(f"Stable frames   {session.stable} / {LOCK_FRAMES}", 929, 196, amber)
    if session.state is State.READ:
        label(f"Voting   {len(session.samples)} / {VOTE_FRAMES}", 929, 196, amber)
        if session.pending:
            count = len(session.samples) + len(session.pending)
            label(f"Captured   {count} / {VOTE_FRAMES}", 929, 266, muted)
    if session.state in (State.LOCK, State.READ):
        label(f"Sharpness   {session.focus:.2f}", 929, 232, muted)
    if session.solution:
        results = session.solution.results
        exact = sum(r.status == "exact" for r in results)
        checks = sum(r.status == "tentative" for r in results)
        label(f"{exact} exact   {checks} check   {len(results)-exact-checks} missing", 929, 196, green, 0.53)
        for i, item in enumerate(results):
            y = 239 + i * 35
            label(item.word, 929, y, white, min(0.59, 9/len(item.word)))
            status = "CHECK" if item.status == "tentative" else item.status.upper()
            label(status, 1165, y, {"EXACT": green, "CHECK": amber, "MISSING": muted}[status], 0.55)
    label(f"Full detections   {session.detections}/{session.frames}  ({session.detection_rate:.1%})",
          929, 607, muted, 0.52)
    label(f"Voted grids   {session.reads}    Searches   {session.searches}", 929, 636, muted, 0.52)
    label("Y  Exit T4    R  Reset + reload    Tab  List    K  Points    Space  Pause    M  Mirror    S  Snapshot    Q  Quit",
          20, 690, green, 0.61)
    return view
