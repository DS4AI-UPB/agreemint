"""
Colors of the figures and the audit page.

The default series colors start with the mint and lavender of the package logo; heatmaps use a
mint ramp. Colors can be changed per call (``colors=``, ``ramp=``) or for the session with
`set_colors`. Any matplotlib color name, hex code, CSS ``rgb()`` string or RGB tuple is accepted.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from . import errors

__all__ = ["DEFAULT_COLORS", "DEFAULT_RAMP", "to_hex", "palette", "ramp", "set_colors", "reset_colors",
           "ink_on", "interpolate", "mix", "current_colors"]

DEFAULT_COLORS = ["#0e9f75", "#8861d0", "#eb6834", "#2a78d6", "#e34948", "#2b519c", "#eda100", "#e87ba4"]
DEFAULT_RAMP = ["#edf5f1", "#c0e0d1", "#8ecdb2", "#49bb92", "#00a277", "#008662", "#006b4d", "#04513a"]
DARK_TEXT, LIGHT_TEXT = "#0b0b0b", "#ffffff"

_state = {"colors": None, "ramp": None}
_HEX = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_CSS = re.compile(r"^rgba?\(\s*([\d.]+%?)\s*[, ]\s*([\d.]+%?)\s*[, ]\s*([\d.]+%?)(?:\s*[,/]\s*[\d.]+%?)?\s*\)$", re.I)


def _hex(channels) -> str:
    return "#%02x%02x%02x" % tuple(round(v) for v in channels)


def _is_rgb_sequence(c) -> bool:
    return isinstance(c, Sequence) and not isinstance(c, str) and len(c) in (3, 4) \
        and all(isinstance(v, (int, float)) for v in c)


def _is_one_color(spec) -> bool:
    return isinstance(spec, str) or _is_rgb_sequence(spec)


def _scaled(channels, scale) -> str:
    if any(v > scale for v in channels):
        raise errors.channel_too_high(scale, channels)
    return _hex(v * 255 / scale for v in channels)


def _css_channel(v: str) -> float:
    return float(v[:-1]) * 2.55 if v.endswith("%") else float(v)


def _hex_from_string(c: str) -> str:
    s = c.strip()
    m = _HEX.match(s)
    if m:
        digits = m.group(1)
        if len(digits) == 3:
            digits = "".join(ch * 2 for ch in digits)
        return "#" + digits.lower()
    m = _CSS.match(s)
    if m:
        return _scaled([_css_channel(v) for v in m.groups()], 255)
    try:
        from matplotlib.colors import to_hex as matplotlib_hex
        return matplotlib_hex(s)
    except (ImportError, ValueError):
        raise errors.unreadable_color(c, named=True) from None


def _hex_from_sequence(c) -> str:
    channels = list(c[:3])
    if any(v < 0 for v in channels):
        raise errors.negative_channel(c)
    # Floats (or fractional values) up to 1 are on the 0-1 scale, as in matplotlib; integers on 0-255.
    unit_scale = all(isinstance(v, float) for v in channels) or any(not float(v).is_integer() for v in channels)
    scale = 1 if unit_scale and max(channels) <= 1 else 255
    return _scaled(channels, scale)


def to_hex(c) -> str:
    """
    Convert a color to ``#rrggbb``.

    Parameters
    ----------
    c : str or sequence of numbers
        A hex code (``"#0e9f75"`` or ``"0e9"``), a CSS ``rgb()``/``rgba()`` string, a matplotlib color
        name (needs matplotlib), or 3 or 4 channels on the 0-1 or 0-255 scale.

    Returns
    -------
    str

    Examples
    --------
    >>> to_hex((14, 159, 117))
    '#0e9f75'
    >>> to_hex("rgb(100%, 0%, 0%)")
    '#ff0000'
    """
    if isinstance(c, str):
        return _hex_from_string(c)
    if _is_rgb_sequence(c):
        return _hex_from_sequence(c)
    raise errors.unreadable_color(c)


def _rgb(color) -> tuple[int, int, int]:
    digits = to_hex(color).lstrip("#")
    return tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4))


def palette(colors=None) -> list[str]:
    """
    The series colors: those given, those set with `set_colors`, or the defaults.

    Parameters
    ----------
    colors : color or list of colors, optional

    Returns
    -------
    list of str
        Hex codes.
    """
    spec = colors if colors is not None else _state["colors"]
    if spec is None:
        return list(DEFAULT_COLORS)
    if _is_one_color(spec):
        return [to_hex(spec)]
    out = [to_hex(c) for c in spec]
    if not out:
        raise errors.empty_colors()
    return out


def mix(a, b, t: float) -> str:
    """Mix two colors: ``t = 0`` gives ``a``, ``t = 1`` gives ``b``."""
    return _hex(x + (y - x) * t for x, y in zip(_rgb(a), _rgb(b)))


def ramp(spec=None) -> list[str]:
    """
    The sequential color stops of the heatmaps: those given, those set with `set_colors`, or the mint
    defaults. A single color is expanded into a light-to-dark ramp of that hue.

    Returns
    -------
    list of str
    """
    return _ramp_stops(spec)


def _ramp_stops(spec) -> list[str]:
    spec = spec if spec is not None else _state["ramp"]
    if spec is None:
        return list(DEFAULT_RAMP)
    if _is_one_color(spec):
        c = to_hex(spec)
        return [mix(c, "#f4f4f2", 0.92), mix(c, "#ffffff", 0.55), c, mix(c, "#000000", 0.45)]
    out = [to_hex(c) for c in spec]
    if len(out) < 2:
        raise errors.short_ramp()
    return out


def interpolate(stops: Sequence[str], t: float) -> str:
    """The color at position ``t`` (0 to 1) along a list of color stops."""
    t = min(1.0, max(0.0, float(t)))
    position = t * (len(stops) - 1)
    i = min(int(position), len(stops) - 2)
    return mix(stops[i], stops[i + 1], position - i)


def _linear(channel: int) -> float:
    v = channel / 255
    return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4


def ink_on(color: str) -> str:
    """Black or white, whichever has more contrast as text on the given background color."""
    r, g, b = (_linear(v) for v in _rgb(color))
    # Relative luminance and contrast ratios as defined by WCAG 2.
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return DARK_TEXT if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else LIGHT_TEXT


def current_colors():
    """The series colors set with `set_colors`, or None."""
    return _state["colors"]


def set_colors(colors=None, ramp=None) -> None:
    """
    Set the colors of figures and audit pages for the rest of the session.

    Parameters
    ----------
    colors : list of colors, optional
        Series colors (categorical); left out, the current ones are kept.
    ramp : color or list of colors, optional
        Heatmap ramp, from low to high values; left out, the current one is kept.

    See Also
    --------
    reset_colors : go back to the defaults.
    """
    if colors is not None:
        palette(colors)
    if ramp is not None:
        _ramp_stops(ramp)
    # Both are checked before either is set, so that a bad ramp leaves the colors as they were.
    _state.update({key: value for key, value in (("colors", colors), ("ramp", ramp)) if value is not None})


def reset_colors() -> None:
    """Restore the default colors."""
    _state["colors"] = _state["ramp"] = None
