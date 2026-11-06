"""The agreemint wordmark as inline SVG (internal)."""
from __future__ import annotations

__all__ = ["LOGO", "logo_svg"]

PITCH = 3
COLORS = {"A": "#b9a0f5", "M": "#1fc79b", "V": "#0e9f75"}

# The wordmark. A: the letters of "agree", M: the letters of "mint" and the blade of the leaf that stands for
# the i, V: the vein and stem of that leaf.
WORDMARK = (
    "............................................................MM..................",
    "...........................................................MVMM............MM...",
    ".AAAAAA...AAAAAAA.AA.AAAA..AAAAAA...AAAAAA..MMMMMMMMMMM...MMVMM.MMMMMMM..MMMMMMM",
    "......AA.AA....AA.AAAA....AA....AA.AA....AA.MM...MM...MM..MVMM..MM....MM...MM...",
    ".AAAAAAA.AA....AA.AA......AAAAAAAA.AAAAAAAA.MM...MM...MM.MMVMM..MM....MM...MM...",
    "AA....AA.AA....AA.AA......AA.......AA.......MM...MM...MM.MVMM...MM....MM...MM...",
    ".AAAAAAA..AAAAAAA.AA.......AAAAAAA..AAAAAAA.MM...MM...MM..V.....MM....MM....MMMM",
    "...............AA...............................................................",
    "..........AAAAAA................................................................",
)


def _runs(row: str) -> list[tuple[int, int, str]]:
    runs, start = [], 0
    for c in range(1, len(row) + 1):
        if c == len(row) or row[c] != row[start]:
            if row[start] != ".":
                runs.append((start, c - start, row[start]))
            start = c
    return runs


def logo_svg() -> str:
    """The wordmark as an SVG string built from its pixel rows."""
    paths: dict[str, list[str]] = {pixel: [] for pixel in COLORS}
    for r, row in enumerate(WORDMARK):
        for start, length, pixel in _runs(row):
            paths[pixel].append(f"M{start * PITCH} {r * PITCH}h{length * PITCH}v{PITCH}h-{length * PITCH}z")
    width, height = len(WORDMARK[0]) * PITCH, len(WORDMARK) * PITCH
    body = "".join(f'<path fill="{COLORS[pixel]}" d="{"".join(d)}"/>' for pixel, d in paths.items())
    return (f'<svg class="logo" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
            f'aria-label="agreemint" shape-rendering="crispEdges">{body}</svg>')


LOGO = logo_svg()
