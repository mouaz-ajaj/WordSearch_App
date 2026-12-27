"""Optional single-frame check with the saved T3 camera set, from the app folder."""

import cv2 as cv
import numpy as np

from ar_wordsearch.live import read_sample
from ar_wordsearch.perspective import cell_span
from ar_wordsearch.search import load_words
from ar_wordsearch.solver import solve
from ar_wordsearch.temporal import MIN_SHARPNESS, sharpness
from T3_3.measure import detect, samples, write_table
from T3_4.measure import reference_paths
from T4_4.measure import APP, OUT


def main():
    words = load_words(APP / "Print_Tests/example_4/words.txt")
    names = (APP / "T2_5/reference_grids.txt").read_text(encoding="utf8").splitlines()
    rows = []
    for group, path, ref, angle in samples():
        if group != "camera":
            continue
        image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
        grid, layout, _ = detect(image)
        low, high = cell_span(grid.corners, layout.rows, layout.cols)
        focus = sharpness(grid.warped)
        # Score the still even if live mode would abstain due to blur.
        views = read_sample(grid, layout)
        answer = solve(views, words) if views else None
        truth = reference_paths(ref, words)
        exact = checks = 0
        oriented = answer is not None and not answer.ambiguous and answer.view.clockwise == angle
        if oriented:
            for result in answer.results:
                if any((result.word, m.cells) in truth for m in result.matches):
                    exact += result.status == "exact"
                    checks += result.status == "tentative"
        rows.append(dict(sample=names.index(path.name)+1, min_px=round(low, 2), max_px=round(high, 2),
                         sharpness=round(float(focus), 3), passes_focus=int(focus >= MIN_SHARPNESS),
                         angle_ok=int(oriented), exact=exact, check=checks, expected=len(truth)))
    if rows:
        write_table(OUT / "camera.csv", rows)
        print(f"Measured {len(rows)} saved frames. No temporal votes.")
    else:
        print("No local T3 camera frames available. Existing measurements unchanged.")


if __name__ == "__main__":
    main()
