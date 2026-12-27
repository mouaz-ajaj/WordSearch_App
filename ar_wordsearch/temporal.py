"""T4.3: reject blurred frames and vote independently in each T3 orientation."""

from collections import Counter
from dataclasses import replace

import cv2 as cv
import numpy as np

if __package__:
    from .dimensions import CELL_PX
    from .reader import UNKNOWN
else:
    from dimensions import CELL_PX
    from reader import UNKNOWN


VOTE_FRAMES = 5
MIN_SHARPNESS = 0.16


def sharpness(warped):
    """Contrast-normalized gradient strength in the weakest direction of the ink."""
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (3, 3), 0).astype(np.float32)

    def interior(a):
        # Ignore the printed border and grid lines.
        tiles = a.reshape(len(a) // CELL_PX, CELL_PX, -1, CELL_PX)
        return tiles[:, 6:-6, :, 6:-6].ravel()

    dx = interior(cv.Sobel(gray, -1, 1, 0, scale=1/8))
    dy = interior(cv.Sobel(gray, -1, 0, 1, scale=1/8))
    xx, xy, yy = (np.mean(a * b) for a, b in ((dx, dx), (dx, dy), (dy, dy)))
    weak, strong = np.linalg.eigvalsh([[xx, xy], [xy, yy]])
    # Directional motion can leave many sharp edges parallel to the movement.
    if weak < 0.63**2 * strong:
        return 0.0
    # A shadow changes the mean brightness of whole tiles. Measure contrast
    # within cells so the shadow itself is not mistaken for motion blur.
    tiles = gray.reshape(len(gray)//CELL_PX, CELL_PX, -1, CELL_PX)[:, 6:-6, :, 6:-6]
    contrast = np.sqrt(tiles.var(axis=(1, 3)).mean())
    return np.sqrt(max(0, weak)) / max(1, contrast)


def compare_grid(reference, current):
    """Return visible change and an estimated obstruction mask, or reject the pose."""
    def tiles(image):
        cells = image.reshape(len(image)//16, 16, -1, 16)[:, 2:-2, :, 2:-2]
        cells = cells.transpose(0, 2, 1, 3).reshape(len(image)//16, -1, 144)
        mean = cells.mean(axis=2)
        std = cells.std(axis=2)
        return (cells-mean[..., None]) / np.maximum(std[..., None], 1), mean, std

    a, paper, contrast = tiles(reference)
    b, level, spread = tiles(current)
    correlation = (a*b).mean(axis=2)
    # Distinguish contiguous missing ink from a different set of letters.
    # A matching bright empty margin across a row suggests a one-cell ORB slip.
    dim = level < 0.88 * paper
    obscured = (correlation < 0.60) & (dim | (spread < 0.40*contrast) | (spread > 1.8*contrast))
    # A shadow boundary can bisect a column of otherwise readable letters.
    # Allow only a narrow transition next to clearly matched, dimmed cells.
    shade = (correlation > 0.85) & dim
    if shade.mean() > 0.15:
        kernel = np.ones((3, 3), np.uint8)
        adjacent = cv.dilate(shade.astype(np.uint8), kernel)
        bright = cv.dilate(((correlation > 0.85) & ~dim).astype(np.uint8), kernel)
        obscured &= ~((adjacent != 0) & (bright != 0) & (spread > 0.65 * contrast))
    neighbours = cv.boxFilter(obscured.astype(np.uint8), cv.CV_16U, (3, 3),
                              normalize=False, borderType=cv.BORDER_CONSTANT)
    covered = obscured & (neighbours >= 3)
    if covered.mean() > 0.32:
        return None
    blank = (correlation < 0.35) & ~dim
    if np.any(blank.mean(axis=0) >= 0.90) or np.any(blank.mean(axis=1) >= 0.90):
        return None
    visible = ~covered
    if np.mean(correlation[visible] < 0.75) >= 0.18:
        return None
    change = np.abs(a-b).mean(axis=2)[visible].mean()
    return float(change), covered


def vote_cell(readings):
    """One vote per frame. An abstention never lowers the required majority."""
    counts = Counter(r.letter for r in readings if r.letter != "?")
    if not counts or max(counts.values()) <= len(readings) // 2:
        return UNKNOWN
    winner = counts.most_common(1)[0][0]
    support = sorted((r for r in readings if r.letter == winner), key=lambda r: r.confidence)
    # Keep a real top-three ranking for T3's tolerant search.
    representative = support[len(support) // 2]
    return replace(representative, review=representative.review or len(counts) > 1)


def vote_views(samples):
    """The fixed warp keeps the same (angle, row, col) across every ballot."""
    votes = []
    for group in zip(*samples):
        first = group[0]
        readings = {key: vote_cell([v.readings[key] for v in group]) for key in first.readings}
        votes.append(replace(first, readings=readings))
    return votes


def matrix_key(views):
    """Only letter changes in the four ordered matrices trigger another search."""
    return tuple((v.clockwise, v.rows, v.cols, ''.join(v.readings[k].letter for k in sorted(v.readings)))
                 for v in views)
