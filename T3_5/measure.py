"""Controlled T3.5 checks plus timing for search only, excluding the camera and reader."""

import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

APP = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(APP))

from ar_wordsearch.reader import Candidate, Reading, UNKNOWN
from ar_wordsearch.search import search_words
from T3_3.measure import write_table


def known(ch):
    return Reading(ch, 0.95, 0.12, False, (Candidate(ch, 0.95),))


def ambiguous(ch, alternative, third=False, review=True):
    candidates = [Candidate(ch, 0.83)]
    if third:
        candidates.append(Candidate("Z", 0.82))
    candidates.append(Candidate(alternative, 0.81))
    return Reading(ch, 0.83, 0.01 if third else 0.02, review, tuple(candidates))


def main():
    os.chdir(APP)
    rows = []
    base = {(0,c):known(ch) for c,ch in enumerate("CAMERA")}
    wrong = {0:ambiguous("G","C"), 2:ambiguous("N","M",True), 5:ambiguous("X","A")}
    cases = [
        ("unchanged", {}, "exact"),
        ("second choice", {0:wrong[0]}, "tentative"),
        ("second and third choices", {0:wrong[0],2:wrong[2]}, "tentative"),
        ("three changes", wrong, "missing"),
        ("confident mismatch", {0:ambiguous("G","C",review=False)}, "missing"),
        ("outside top three", {2:ambiguous("N","W",True)}, "missing"),
        ("missing image", {5:UNKNOWN}, "missing"),
    ]
    for name, changes, expected in cases:
        grid = base.copy()
        for col, reading in changes.items():
            grid[0,col] = reading
        result = search_words(grid, ["CAMERA"])[0]
        if result.status != expected:
            raise AssertionError(name)
        rows.append(dict(case=name, expected=expected, observed=result.status,
                         edits=len(result.matches[0].changes) if result.matches else 0))
    write_table("T3_5/controlled.csv", rows)

    rng = np.random.default_rng(345)
    letters = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (16, 16))
    words = ["CAMERA","ANGLE","FOCUS","ZOOM","PIXEL","FILTER","SERIES","ROBOT","SCALE","BLUR"]
    for i, word in enumerate(words[:6]):
        letters[i,:len(word)] = list(word)
    grid = {k:known(ch) for k,ch in np.ndenumerate(letters)}
    grid[0,0] = wrong[0]
    grid[0,2] = wrong[2]
    grid[1,0] = wrong[5]
    times = []
    for _ in range(31):
        t = perf_counter()
        result = search_words(grid, words)
        times.append((perf_counter()-t)*1000)
    if [w.status for w in result] != ["tentative"]*2 + ["exact"]*4 + ["missing"]*4:
        raise AssertionError("Unexpected artificial-grid matches")
    timing = dict(rows=16, cols=16, words=10, repeats=30, median_ms=round(float(np.median(times[1:])),3))
    write_table("T3_5/search_timing.csv", [timing])
    print("Controlled checks:", len(rows), timing)


if __name__ == "__main__":
    main()
