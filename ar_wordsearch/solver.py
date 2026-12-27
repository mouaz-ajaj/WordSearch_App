"""T3.4/5. Compare four orientations and keep paths in both coordinate systems."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .glyphs import normalize
    from .lighting import combine
    from .reader import read_grid
    from .search import load_words, search_words
else:
    from glyphs import normalize
    from lighting import combine
    from reader import read_grid
    from search import load_words, search_words


def word_sources(source=0, explicit=None):
    """Prefer an explicit list, then one next to the input, then the app default."""
    app = Path(__file__).resolve().parent.parent
    if explicit:
        p = Path(explicit).resolve()
        load_words(p)
        return [p]
    choices = []
    if not isinstance(source, int):
        path = Path(source).resolve()
        choices.append((path if path.is_dir() else path.parent) / "words.txt")
    choices.append(app / "words.txt")
    choices.extend(sorted((app / "Print_Tests").glob("example_*/words.txt")))
    return list(dict.fromkeys(p for p in choices if p.is_file()))


@dataclass
class Orientation:
    clockwise: int
    rows: int
    cols: int
    readings: dict
    original: dict  # upright position -> T2.4 position


def read_orientations(glyphs, layout, initial=None, alternate=None):
    views = _orientations(glyphs, layout, initial)
    if alternate is not None:
        for view, other in zip(views, _orientations(alternate, layout)):
            view.readings = {k: combine(v, other.readings[k]) for k, v in view.readings.items()}
    return views


def _orientations(glyphs, layout, initial=None):
    """Rotate the cell positions AND the ink. Segmentation is shared across turns."""
    positions = np.arange(layout.rows * layout.cols).reshape(layout.rows, layout.cols)
    views = []
    for turns in range(4):
        order = np.rot90(positions, -turns)
        original = {key: divmod(int(order[key]), layout.cols) for key in np.ndindex(order.shape)}
        if turns == 0:
            readings = initial if initial is not None else read_grid(glyphs)
        else:
            rotated = {}
            for key, source in original.items():
                g = glyphs[source]
                # Recenter after rotation to avoid a one-pixel shift for odd widths.
                ink = np.rot90(g.component, -turns)
                rotated[key] = replace(g, component=ink, normalized=normalize(ink))
            readings = read_grid(rotated)
        views.append(Orientation(turns*90, *order.shape, readings, original))
    return views


@dataclass
class Solution:
    view: Orientation
    results: tuple
    counts: tuple
    tied_angles: tuple
    word_file: str

    @property
    def ambiguous(self):
        return len(self.tied_angles) != 1

    @property
    def mapped_readings(self):
        return {self.view.original[k]: v for k, v in self.view.readings.items()}


def solve(views, words, word_file="words.txt"):
    """Each listed word gets one vote, independent of repetitions and intersections."""
    trials = []
    for view in views:
        results = search_words(view.readings, words)
        found = {r.word for r in results if r.matches}
        certain = {r.word for r in results if r.status == "exact"}
        trials.append(((len(found), len(certain)), view, results))
    best = max(score for score, _, _ in trials)
    ties = tuple(v.clockwise for score, v, _ in trials if score == best)
    _, view, results = next(t for t in trials if t[0] == best)
    counts = tuple(dict(clockwise=v.clockwise, found=score[0], exact=score[1])
                   for score, v, _ in trials)
    return Solution(view, results, counts, ties, word_file)


def solution_data(solution, cells):
    """A match uses upright indices. warp_cells and image_centers refer to the input."""
    view = solution.view
    words = []
    for result in solution.results:
        entry = asdict(result)
        entry["found"] = bool(result.matches)
        entry["uncertain"] = bool(result.matches) and (result.status == "tentative" or solution.ambiguous)
        for hit in entry["matches"]:
            keys = [view.original[k] for k in hit["cells"]]
            hit["warp_cells"] = keys
            hit["image_centers"] = [cells[k].image_center for k in keys]
        words.append(entry)
    return dict(word_file=solution.word_file, clockwise=view.clockwise,
                ambiguous=solution.ambiguous, tied_angles=solution.tied_angles,
                orientation_scores=solution.counts, rows=view.rows, cols=view.cols,
                index_base=0, words=words)


def letter_rows(solution):
    v = solution.view
    return ["".join(v.readings[r, c].letter for c in range(v.cols)) for r in range(v.rows)]


def solution_preview(warped, solution, controls="V Solve   Tab List   H Read   E Save   Space Resume   Q Quit"):
    """Inspect the T3 results on a copy of the upright grid, before camera projection."""
    canvas = np.full((650, 1280, 3), (38, 29, 20), np.uint8)
    white, green, amber, gray = (240, 245, 248), (145, 235, 185), (55, 192, 255), (177, 175, 169)
    view = solution.view
    step = 536 // max(view.rows, view.cols)
    w, h = view.cols*step, view.rows*step
    x0, y0 = (600-w)//2, 63+(552-h)//2
    upright = np.rot90(warped, -(view.clockwise//90))
    image = cv.resize(upright, (w, h), interpolation=cv.INTER_AREA)
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    overlay = image.copy()

    def label(text, x, y, color=white, size=0.60, thick=1):
        cv.putText(canvas, text, (x, y), 0, size, color, thick, cv.LINE_AA)

    def center(cell):
        r, c = cell
        return c*step+step//2, r*step+step//2

    exact = sum(r.status == "exact" for r in solution.results)
    maybe = sum(r.status == "tentative" for r in solution.results)
    angle = "Angle unresolved" if solution.ambiguous else f"{view.clockwise} deg CW"
    label("T3   /   Word search", 30, 37, green, 0.82, 2)
    label(angle, 336, 37, amber if solution.ambiguous else white, 0.65)
    label(f"{exact} exact     {maybe} check     {len(solution.results)-exact-maybe} missing",
          618, 37, green, 0.78, 2)
    name = solution.word_file if solution.word_file.isascii() else "Selected word list"
    label(f"List   {name[-40:]}", 618, 76)
    label("WORD", 618, 115, gray)
    label("RESULT", 862, 115, gray)
    label("START      DIR     HITS", 1000, 115, gray)
    for i, result in enumerate(solution.results):
        y = 153+i*38
        check = result.status == "tentative"
        ink = (amber if check else green) if result.matches else gray
        label(result.word, 618, y, white, min(0.69, 12/len(result.word)), 2)
        label("CHECK" if check else result.status.upper(), 862, y, ink, 0.59, 2)
        if result.matches:
            hit = result.matches[0]
            label(str(hit.start), 1000, y)
            label(hit.direction, 1110, y)
            label(str(len(result.matches)), 1200, y)
            for m in result.matches:
                cv.line(overlay, center(m.start), center(m.cells[-1]),
                        (0, 159, 255) if check else (78, 201, 53), max(5, step//2), cv.LINE_AA)
    canvas[y0:y0+h, x0:x0+w] = cv.addWeighted(image, 0.64, overlay, 0.36, 0)
    line = "    ".join(f"{v['clockwise']} deg: {v['found']}" for v in solution.counts)
    label("Words by rotation", 618, 548, gray)
    label(line, 618, 580, white, 0.65)
    label(controls, 618, 625, green, 0.57)
    label("CHECK = uncertain match. Start uses row, col from zero.", 28, 625, gray, 0.53)
    return canvas
