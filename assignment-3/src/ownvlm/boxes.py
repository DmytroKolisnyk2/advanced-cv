import re
from dataclasses import dataclass, field

import numpy as np

GRID = 1000
LOC_TOKENS = [f"<loc{i:03d}>" for i in range(GRID)]
SPATIAL_WORDS = {
    "left", "right", "top", "bottom", "upper", "lower", "middle", "center", "centre", "front", "back", "behind",
    "corner", "above", "below", "under", "near", "nearest", "closest", "far", "farthest", "furthest", "next",
    "between", "side", "leftmost", "rightmost", "topmost", "edge", "foreground", "background",
}
_LEFT_RIGHT = re.compile(r"\b(left|right)(?=most\b|hand\b|side\b|\b)", re.IGNORECASE)
_DIGIT_FORMAT = re.compile(r"\[\d{1,3}, \d{1,3}, \d{1,3}, \d{1,3}\]")
_LOC_FORMAT = re.compile(r"(?:<loc\d{3}>){4}")
_FLOAT_FORMAT = re.compile(r"\[[01]?\.\d+(?:, [01]?\.\d+){3}\]")


def iou(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    width = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    height = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = width * height
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def to_grid(box, width, height):
    scale = np.array([width, height, width, height], dtype=np.float64)
    cells = np.floor(GRID * np.asarray(box, dtype=np.float64) / scale)
    return np.clip(cells, 0, GRID - 1).astype(int).tolist()


def from_grid(cells, width, height):
    scale = np.array([width, height, width, height], dtype=np.float64)
    return ((np.asarray(cells, dtype=np.float64) + 0.5) / GRID * scale).tolist()


def format_box(cells, style):
    if style == "digits":
        return "[" + ", ".join(f"{c:03d}" for c in cells) + "]"
    if style == "loc":
        return "".join(LOC_TOKENS[c] for c in cells)
    if style == "floats":
        return "[" + ", ".join(f"{c / GRID:.2f}" for c in cells) + "]"
    raise ValueError(style)


@dataclass
class ParsedBox:
    cells: list | None
    flags: set = field(default_factory=set)

    @property
    def ok(self):
        return self.cells is not None


def parse_box(text, style):
    text = text.strip()
    if style == "digits":
        numbers = [int(n) for n in re.findall(r"\d+", text)]
        clean = _DIGIT_FORMAT.fullmatch(text) is not None
    elif style == "loc":
        numbers = [int(n) for n in re.findall(r"<loc(\d{3})>", text)]
        clean = _LOC_FORMAT.fullmatch(text) is not None
    elif style == "floats":
        numbers = [round(float(n) * GRID) for n in re.findall(r"\d*\.\d+|\d+", text)]
        clean = _FLOAT_FORMAT.fullmatch(text) is not None
    else:
        raise ValueError(style)
    flags = set()
    if not clean:
        flags.add("extra_text")
    if len(numbers) < 4:
        flags.add("missing")
        return ParsedBox(None, flags)
    if len(numbers) > 4:
        flags.add("extra_numbers")
    x1, y1, x2, y2 = numbers[:4]
    if max(x1, y1, x2, y2) > GRID - 1:
        flags.add("out_of_range")
        x1, y1, x2, y2 = (min(v, GRID - 1) for v in (x1, y1, x2, y2))
    if x1 > x2 or y1 > y2:
        flags.add("swapped")
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
    if x1 == x2 or y1 == y2:
        flags.add("empty")
    return ParsedBox([x1, y1, x2, y2], flags)


def decode_answer(text, style, width, height):
    parsed = parse_box(text, style)
    box = from_grid(parsed.cells, width, height) if parsed.ok else None
    return box, parsed.flags


def flip_box(box, width):
    x1, y1, x2, y2 = box
    return [width - x2, y1, width - x1, y2]


def flip_cells(cells):
    x1, y1, x2, y2 = cells
    return [GRID - 1 - x2, y1, GRID - 1 - x1, y2]


def swap_left_right(phrase):
    def swap(match):
        word = match.group(1)
        other = "right" if word.lower() == "left" else "left"
        if word.isupper():
            return other.upper()
        if word[0].isupper():
            return other.capitalize()
        return other
    return _LEFT_RIGHT.sub(swap, phrase)


def has_left_right(phrase):
    return _LEFT_RIGHT.search(phrase) is not None


def has_spatial_word(phrase):
    return any(word in SPATIAL_WORDS for word in re.findall(r"[a-z]+", phrase.lower()))
