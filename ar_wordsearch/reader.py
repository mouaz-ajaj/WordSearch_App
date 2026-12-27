"""T3.2: compare isolated uppercase glyphs with generated OpenCV templates."""

from dataclasses import dataclass
from functools import lru_cache
from string import ascii_uppercase as ALPHABET

import cv2 as cv
import numpy as np

if __package__:
    from .glyphs import isolate, ink_mask
else:
    from glyphs import isolate, ink_mask


FONTS = (cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX,
         cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX)
STROKES = (1, 2)
MIN_SCORE = 0.55
REVIEW_SCORE = 0.72
REVIEW_GAP = 0.04


@dataclass(frozen=True)
class Candidate:
    letter: str
    score: float


@dataclass(frozen=True)
class Reading:
    letter: str
    confidence: float
    gap: float
    review: bool
    candidates: tuple


UNKNOWN = Reading("?", 0.0, 0.0, True, ())


def render_template(letter, font, thickness, baseline=False):
    """Draw one reference on paper and process it exactly like a T3.1 cell."""
    paper = np.full((40, 40), 245, np.uint8)
    scale = 0.82
    (w, h), _ = cv.getTextSize(letter, font, scale, thickness)
    cv.putText(paper, letter, ((40-w)//2, (40+h)//2), font, scale, 15, thickness, cv.LINE_AA)
    glyph = isolate(paper, ink_mask(paper, baseline))
    if not glyph.valid:
        raise ValueError(f"Unusable template: {letter}, font {font}, thickness {thickness}")
    return glyph.normalized


def smooth(tile):
    # Compare a softened copy to reduce sensitivity to jagged edges.
    return cv.GaussianBlur(tile, (7, 7), 0)


def centered_vectors(tiles):
    """Mean subtraction and unit length give the zero-shift TM_CCOEFF_NORMED formula."""
    data = np.asarray(tiles, dtype=np.float32).reshape(len(tiles), -1).copy()
    data -= data.mean(axis=1, keepdims=True)
    return data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-8)


@lru_cache(maxsize=2)
def template_bank(baseline=False):
    # Each of the eight rows contains A..Z in the same order.
    tiles = np.array([smooth(render_template(ch, font, thickness, baseline))
                      for font in FONTS for thickness in STROKES for ch in ALPHABET])
    return tiles, centered_vectors(tiles)


def rank_letters(scores):
    """Collapse font variants before choosing three distinct letters."""
    best = np.clip(scores.reshape(-1, 26).max(axis=0), -1, 1)
    indices = np.argsort(-best, kind="stable")[:3]
    candidates = tuple(Candidate(ALPHABET[i], float(best[i])) for i in indices)
    first, second, _ = candidates
    gap = first.score - second.score
    letter = first.letter if first.score >= MIN_SCORE else "?"
    review = first.score < REVIEW_SCORE or gap < REVIEW_GAP
    return Reading(letter, max(first.score, 0.0), gap, review, candidates)


def shape_scores(scores, tile):
    """T3.3. Refine close matches using the binary shape, before discarding alternatives."""
    best = scores.reshape(-1, 26).max(axis=0)
    leader = ALPHABET[best.argmax()]
    if leader not in "OCGQDIJ":
        return best
    ys, xs = np.nonzero(tile)
    crop = tile[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    if leader in "IJ":
        # A J bends left at its foot. An I usually stays centered.
        if 0.4 < w/h < 0.85 and abs(best[8] - best[9]) < 0.05:
            top = np.nonzero(crop[:h//4])[1].mean()
            foot = np.nonzero(crop[-(h//4):])[1].mean()
            if (top-foot)/w > 0.10:
                best[9] += 0.035
        return best

    contours, hierarchy = cv.findContours(tile, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    holes = sum(parent >= 0 and cv.contourArea(c) >= 9
                for c, parent in zip(contours, hierarchy[0, :, 3]))
    if holes == 1:
        # A clear enclosed hole is evidence against C or G. Broken outlines
        # are not evidence against O, so no penalty when a hole is missing.
        best[ALPHABET.index("C")] -= 0.045
        best[ALPHABET.index("G")] -= 0.045
        # Both O and Q have a hole. The last 4x4 block tests for a tail.
        o, q = ALPHABET.index("O"), ALPHABET.index("Q")
        tail = cv.countNonZero(crop[-4:, -4:]) / 16
        if 0.7 < w/h < 1.15 and tail >= 0.5 and best.max() - best[q] < 0.065:
            best[q] += 0.055
            best[o] -= 0.015
    return best


def refine_scores(images, scores, vectors):
    """Batch the same nine TM_CCOEFF_NORMED offsets for the 12 shortlisted styles."""
    h, w = images[0].shape
    # Bound the temporary arrays even on a large grid.
    for start in range(0, len(images), 64):
        batch = images[start:start+64]
        block = scores[start:start+64]
        by_style = block.reshape(len(batch), -1, 26)
        shortlist = np.argsort(-by_style.max(axis=1), axis=1)[:, :6]
        selected = np.take_along_axis(by_style, shortlist[:, None, :], axis=2)
        styles = np.argsort(-selected, axis=1)[:, :2]
        indices = (styles * 26 + shortlist[:, None, :]).reshape(len(batch), -1)
        padded = np.pad(batch, ((0, 0), (1, 1), (1, 1)))
        tiles = np.stack([padded[:, y:y+h, x:x+w] for y in range(3) for x in range(3)], axis=1)
        shifts = centered_vectors(tiles.reshape(-1, h, w)).reshape(len(batch), 9, -1)
        peak = (shifts @ vectors[indices].transpose(0, 2, 1)).max(axis=1)
        np.put_along_axis(block, indices, peak, axis=1)


def read_grid(glyphs, use_shape=True, baseline=False):
    """Read the supplied orientation. Invalid cells keep their original position."""
    readings = dict.fromkeys(glyphs, UNKNOWN)
    keys = [k for k, g in glyphs.items() if g.valid and np.ptp(g.normalized) > 0]
    if not keys:
        return readings
    _, vectors = template_bank(baseline)
    images = [smooth(glyphs[k].normalized) for k in keys]
    # Compare every cell against all 208 references in one matrix product.
    centered = centered_vectors(images) @ vectors.T
    refine_scores(images, centered, vectors)
    for key, scores in zip(keys, centered):
        readings[key] = rank_letters(shape_scores(scores, glyphs[key].normalized)
                                     if use_shape else scores)
    return readings


def reading_arrays(readings, layout):
    shape = (layout.rows, layout.cols)
    letters = np.full(shape, "?", dtype="<U1")
    confidence = np.zeros(shape, np.float32)
    review = np.ones(shape, bool)
    candidates = np.full(shape + (3,), "", dtype="<U1")
    scores = np.full(shape + (3,), np.nan, np.float32)
    for key, item in readings.items():
        letters[key], confidence[key], review[key] = item.letter, item.confidence, item.review
        for i, candidate in enumerate(item.candidates):
            candidates[key + (i,)] = candidate.letter
            scores[key + (i,)] = candidate.score
    return dict(letters=letters, confidence=confidence, review=review,
                candidates=candidates, candidate_scores=scores)


def reading_preview(warped, layout, glyphs, readings, selected):
    """Show the source, three alternatives and the predicted grid on a separate copy."""
    canvas = np.full((528, 1280, 3), (38, 29, 20), np.uint8)
    white, mint, amber, red = (238, 242, 245), (145, 235, 185), (35, 188, 255), (105, 110, 255)
    step = 496 // max(layout.rows, layout.cols)
    w, h = step * layout.cols, step * layout.rows
    y, left, right = (528-h)//2, (544-w)//2, 1008-w//2
    image = cv.resize(warped, (w, h), interpolation=cv.INTER_AREA)
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    canvas[y:y+h, left:left+w] = image

    def centered(text, x, baseline, scale, color, thickness=1):
        width = cv.getTextSize(text, 0, scale, thickness)[0][0]
        cv.putText(canvas, text, (x-width//2, baseline), 0, scale, color, thickness, cv.LINE_AA)

    for (r, c), item in readings.items():
        x, top = right + step*c, y + step*r
        color = red if item.letter == "?" else amber if item.review else white
        cv.rectangle(canvas, (x+1, top+1), (x+step-2, top+step-2), (55, 43, 31), -1)
        centered(item.letter, x+step//2, top+round(0.74*step), step/46, color, 2)
        if (r, c) == selected:
            for start in (x, left + c*step):
                cv.rectangle(canvas, (start+1, top+1), (start+step-2, top+step-2), (250, 175, 40), 2)

    item = readings[selected]
    centered(f"Cell {selected}", 640, 40, 0.68, white)
    canvas[60:188, 576:704] = cv.resize(glyphs[selected].normalized, (128, 128),
                                        interpolation=cv.INTER_NEAREST)[:, :, None]
    if not item.candidates:
        centered("No clear shape", 640, 247, 0.60, red)
        return canvas
    centered("Top 3", 640, 230, 0.68, mint)
    for i, choice in enumerate(item.candidates):
        baseline = 275 + 54*i
        ink = white if i else mint
        cv.putText(canvas, choice.letter, (561, baseline), 0, 0.83, ink, 2, cv.LINE_AA)
        cv.putText(canvas, f"{choice.score:.3f}", (623, baseline), 0, 0.80, ink, 1, cv.LINE_AA)
    centered(f"Gap {item.gap:.3f}", 640, 445, 0.65, white)
    centered("Review" if item.review else "Clear", 640, 489, 0.70, amber if item.review else mint, 2)
    return canvas
