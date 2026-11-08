"""Reading annotation files: `read`, `peek` and the format helpers."""
from .collect import Annotations
from .formats import bio_to_spans, parse_acat, parse_compact
from .layout import Layout, ask_layout, guess_layout, load_layout, save_layout, write
from .peek import peek
from .presets import PRESETS
from .reader import read
from .records import read_labels, read_records

__all__ = ["read", "peek", "read_records", "read_labels", "parse_compact", "bio_to_spans", "PRESETS",
           "parse_acat", "guess_layout", "ask_layout", "save_layout", "load_layout", "write", "Layout", "Annotations"]
