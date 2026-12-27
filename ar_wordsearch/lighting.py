"""T4.5: estimate paper brightness and compare two segmentations of faint ink."""

import cv2 as cv
import numpy as np

if __package__:
    from .dimensions import CELL_PX
    from .glyphs import extract_glyphs
    from .reader import MIN_SCORE, REVIEW_GAP, REVIEW_SCORE, Reading
else:
    from dimensions import CELL_PX
    from glyphs import extract_glyphs
    from reader import MIN_SCORE, REVIEW_GAP, REVIEW_SCORE, Reading


def paper_background(gray):
    # Closing fills narrow dark strokes. Keep the slow variation of the paper.
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
    return cv.GaussianBlur(cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel), (9, 9), 0)


def alternate_glyphs(warped, cells):
    """Leave high-contrast, evenly lit grids on the original fast path."""
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
    inner = gray.reshape(len(gray)//CELL_PX, CELL_PX, -1, CELL_PX)[:, 5:-5, :, 5:-5]
    dark, paper = np.percentile(inner, (4, 90), axis=(1, 3))
    if np.median(paper-dark) >= 90 and np.percentile(paper, 95)-np.percentile(paper, 5) < 48:
        return None
    smooth = cv.GaussianBlur(gray, (3, 3), 0)
    background = paper_background(smooth)
    detail = cv.addWeighted(smooth, 2.5, cv.GaussianBlur(smooth, (0, 0), 2), -1.5, 0)
    ink = cv.subtract(background, detail)
    peak = cv.dilate(ink, np.ones((21, 21), np.uint8))
    mask = np.uint8(ink > np.maximum(5, 0.36 * peak)) * 255
    return extract_glyphs(gray, cells, binary=mask)


def combine(first, second):
    """Keep three distinct candidates. Both masks together still cast one vote."""
    if not first.candidates:
        return second
    if not second.candidates:
        return first
    ranked = sorted(first.candidates + second.candidates, key=lambda c: -c.score)
    best = {}
    for candidate in ranked:
        best.setdefault(candidate.letter, candidate)
    top = tuple(best.values())[:3]
    gap = top[0].score - top[1].score
    score = top[0].score
    conflict = first.letter != second.letter and "?" not in (first.letter, second.letter)
    return Reading(top[0].letter if score >= MIN_SCORE else "?", score, gap,
                   conflict or score < REVIEW_SCORE or gap < REVIEW_GAP, top)
