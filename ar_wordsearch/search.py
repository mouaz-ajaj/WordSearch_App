"""T3.4-5. Straight paths in a grid of Reading objects keyed by (row, col)."""

from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .cells import DIRECTIONS
else:
    from cells import DIRECTIONS


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    words = [s.strip() for s in lines if s.strip()]
    if not 5 <= len(words) <= 10:
        raise ValueError("Expected 5 to 10 words, one per line.")
    if any(not w.isascii() or not w.isalpha() for w in words):
        raise ValueError("Use only letters A-Z, one word per line.")
    return tuple(w.upper() for w in words)


@dataclass(frozen=True)
class Change:
    cell: tuple
    original: str
    replacement: str
    rank: int
    score: float


@dataclass(frozen=True)
class Match:
    start: tuple
    direction: str
    cells: tuple
    changes: tuple


@dataclass(frozen=True)
class WordResult:
    word: str
    status: str
    matches: tuple


def alternative(reading, target):
    """Only a plausible second or third candidate of an uncertain cell can be used."""
    if not reading.review or reading.letter == "?":
        return None
    for rank, candidate in enumerate(reading.candidates[1:3], 2):
        if (candidate.letter == target and candidate.score >= 0.55
                and reading.confidence - candidate.score <= 0.09):
            return rank, candidate.score
    return None


def find_paths(grid, word, budget):
    """Enumerate all distinct paths. A reversed palindrome is the same path."""
    matches = []
    palindrome = word == word[::-1]
    for start, reading in grid.items():
        if reading.letter != word[0] and (not budget or not alternative(reading, word[0])):
            continue
        r, c = start
        for direction, (dr, dc) in DIRECTIONS.items():
            end = r + (len(word)-1)*dr, c + (len(word)-1)*dc
            if end not in grid or (palindrome and end < start):
                continue
            path, changes = [], []
            total_score = 0.0
            for i, letter in enumerate(word):
                key = r + i*dr, c + i*dc
                item = grid.get(key)
                if item is None:
                    break
                if item.letter != letter:
                    option = alternative(item, letter) if len(changes) < budget else None
                    if option is None:
                        break
                    rank, score = option
                    changes.append(Change(key, item.letter, letter, rank, score))
                    total_score += score
                else:
                    total_score += item.confidence
                path.append(key)
            else:
                # One plausible correction cannot rescue a whole path of weak marks.
                if changes and total_score / len(word) < 0.75:
                    continue
                name = direction if len(word) > 1 else "HERE"
                matches.append(Match(start, name, tuple(path), tuple(changes)))
            if len(word) == 1:
                break
    return tuple(matches)


def search_words(grid, words, tolerant=True):
    results = []
    for word in words:
        exact = find_paths(grid, word, 0)
        if exact:
            results.append(WordResult(word, "exact", exact))
            continue
        # Keep at least two observed letters and never invent a word from blanks.
        budget = min(2, len(word)-2) if tolerant else 0
        hits = find_paths(grid, word, budget) if budget > 0 else ()
        results.append(WordResult(word, "tentative" if hits else "missing", hits))
    return tuple(results)
