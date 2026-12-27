"""Reproducible no-grid inputs and two positive controls for T2.5."""

import cv2 as cv
import numpy as np

from tests.test_grid import page


def dots():
    frame = page(kind="blank")
    for y in range(149, 605, 48):
        for x in range(424, 880, 48):
            cv.circle(frame, (x, y), 7, (0, 0, 0), -1)
    return frame


def columns():
    # Two aligned groups of letters with a large central space.
    frame = page()
    frame[136:594, 554:727] = 255
    return frame


def paragraph():
    frame = page(kind="blank")
    lines = ["This page contains a short note.", "The lines start on the same side.",
             "Words have different lengths", "and spaces between them.",
             "A border surrounds the text.", "There are no puzzle cells here.",
             "The next line is quite short.", "End of the note."]
    for i, line in enumerate(lines):
        cv.putText(frame, line, (420, 178 + 49*i), 0, 0.77, (0, 0, 0), 2, cv.LINE_AA)
    return frame


def cases():
    yield "letters", page(), True
    yield "paragraph", paragraph(), False
    yield "empty", np.full((720, 1280, 3), 194, np.uint8), False
    yield "columns", columns(), False
    yield "dots", dots(), False
    yield "ruled", page(kind="lines"), False
    yield "tilted_grid", page(12, 14, 22), True
    yield "blank_paper", page(kind="blank"), False
    yield "tilted_text", page(kind="text", angle=18), False
    yield "text", page(kind="text"), False
    yield "dark", np.zeros((720, 1280, 3), np.uint8), False
    gradient = np.linspace(55, 238, 1280, dtype=np.uint8)
    yield "shadow", np.tile(gradient[None, :, None], (720, 1, 3)), False
