"""
The matched-units core: the units of two annotators matched on chosen identity fields, and the other fields
compared on the matched pairs (internal).

Finding units and labelling them are separate questions. Krippendorff's unitizing family has a coefficient for the
values given to units, computed over the units both coders identified (uAlpha), and recent ABSA studies report the
layers separately: span, pair and tuple F1 with an identification F1 that ignores polarity (DiaASQ), or kappa for the
categorical components apart from span extraction (Shoes-ACOSI). Every measure of agreemint that separates the two
is built on `MatchedUnits`: agreement on the label and the attributes of matched units, conditional agreement per
field, the F1 of combinations of fields and the relation view (argument pairs, relation type and direction).

Units are matched one to one: by equal keys of the identity fields (exact), or by a maximum bipartite matching of
units whose spans overlap (lenient). With exact matching and no annotator repeating an identity within an item,
tuple F1 over the identity and the other fields is the F1 of the identity times the share of matched pairs that agree
on every other field.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from operator import itemgetter

from .utils import NAN, max_matching_pairs

__all__ = ["MatchedUnits", "LABEL", "unit_value"]

#: The label of a unit as units carry it: with its direction for directed relation types.
LABEL = "<label>"


def unit_value(rows: Sequence, field: str, position: int | None = None, aligned: bool = False):
    """
    The value of one field for a unit made of one or more rows: the value itself, None when no row gives one, or the
    values joined as ``"a|b"`` when the rows give several, so that none is lost. With ``aligned``, the values of
    relation arguments are taken in the order of the unit's arguments (see `Row`).
    """
    if len(rows) == 1:
        row = rows[0]
        return row.label if field == LABEL else (row.aligned if aligned else row.keys)[position]
    if field == LABEL:
        values = {r.label for r in rows}
    else:
        values = {(r.aligned if aligned else r.keys)[position] for r in rows} - {None}
    if not values:
        return None
    if len(values) == 1:
        return next(iter(values))
    return "|".join(sorted(map(str, values)))


class MatchedUnits:
    """
    The units of two annotators, matched item by item on a set of identity fields.

    Parameters
    ----------
    pairs : list of (ItemUnits, ItemUnits)
        The units of the two annotators on each item both finished.
    scheme : Scheme
        The annotation scheme.
    identity : sequence of str, optional
        The fields units are matched on; the rows that share their values in an item form one unit. None matches
        the scheme's own units (for relations, the unordered pair of arguments).
    mode : {"exact", "lenient"}
        Match units with equal values (exact), or by a maximum one-to-one matching of units that ``overlaps``
        accepts (lenient).
    overlaps : callable, optional
        For lenient matching: ``overlaps(item, rows_a, rows_b)`` tells whether two units may be matched; ``item``
        is the position of the item in ``pairs``.
    candidates : callable, optional
        For lenient matching: ``candidates(item, units_a, units_b)`` gives, for each unit of the first annotator,
        the units of the second worth trying (or None for all), so that long items need not try every pair.
    """
    def __init__(self, pairs: Sequence, scheme, identity: Sequence[str] | None = None, *, mode: str = "exact",
                 overlaps: Callable | None = None, candidates: Callable | None = None):
        self.scheme = scheme
        self.identity = None if identity is None else tuple(identity)
        positions = None if identity is None else [scheme.fields.index(f) for f in identity]
        self._key = None if positions is None else (itemgetter(*positions) if len(positions) > 1
                                                     else lambda keys, p=positions[0]: (keys[p],))
        self.items: list[tuple[list, int, int]] = []
        for n, (ua, ub) in enumerate(pairs):
            a, b = self._units(ua.rows), self._units(ub.rows)
            if mode == "exact":
                # Equal keys pair up whatever their order: the units are taken in the first annotator's order.
                matched = [(a[k], b[k]) for k in a if k in b]
            else:
                # The size of a maximum matching does not depend on the order of the units.
                keys_a, keys_b = list(a), list(b)
                tried = candidates(n, [a[k] for k in keys_a], [b[k] for k in keys_b]) if candidates else None
                found = max_matching_pairs(keys_a, keys_b, lambda x, y, n=n: overlaps(n, a[x], b[y]), tried)
                matched = [(a[keys_a[i]], b[keys_b[j]]) for i, j in found]
            self.items.append((matched, len(a), len(b)))

    def _units(self, rows: Sequence) -> dict:
        units: dict = {}
        key = self._key
        for row in rows:
            units.setdefault(row.unit if key is None else key(row.keys), []).append(row)
        return units

    @property
    def matched(self) -> int:
        """The number of matched pairs of units."""
        return sum(len(m) for m, _, _ in self.items)

    @property
    def only_a(self) -> int:
        """The number of units only the first annotator marked."""
        return sum(n - len(m) for m, n, _ in self.items)

    @property
    def only_b(self) -> int:
        """The number of units only the second annotator marked."""
        return sum(n - len(m) for m, _, n in self.items)

    def f1_items(self) -> list[tuple[int, int]]:
        """``(matched, units of both)`` for each item, for the bootstrap of `f1`."""
        return [(len(m), na + nb) for m, na, nb in self.items]

    def f1(self, empty: float = NAN) -> float:
        """F1 of the units: twice the matched pairs over the units both annotators marked; ``empty`` without units."""
        total = sum(na + nb for _, na, nb in self.items)
        return 2.0 * self.matched / total if total else empty

    def _position(self, field: str) -> int | None:
        return None if field == LABEL else self.scheme.fields.index(field)

    def _value(self, rows, field: str, position: int | None):
        # The scheme's own units compare relation arguments as the units align them; other identities as oriented.
        return unit_value(rows, field, position, aligned=self.identity is None)

    def value_pairs(self, field: str) -> list[list[tuple]]:
        """
        The values of ``field`` on the matched pairs, item by item, as ``(value_a, value_b)``; pairs where neither
        annotator gave the field a value are left out.
        """
        position = self._position(field)
        out = []
        for matched, _, _ in self.items:
            values = [(self._value(x, field, position), self._value(y, field, position)) for x, y in matched]
            out.append([(va, vb) for va, vb in values if va is not None or vb is not None])
        return out

    def agreement_items(self, field: str) -> list[tuple[int, int]]:
        """
        ``(agreeing, matched)`` for each item: the matched pairs whose values of ``field`` agree (two empty values
        agree, as they do in tuple F1), and all matched pairs.
        """
        position = self._position(field)
        return [(sum(self._value(x, field, position) == self._value(y, field, position) for x, y in matched),
                 len(matched)) for matched, _, _ in self.items]

    def agree_on_all(self, fields: Sequence[str]) -> int:
        """The matched pairs whose values agree on every one of ``fields`` (two empty values agree)."""
        positions = [(f, self._position(f)) for f in fields]
        return sum(all(self._value(x, f, p) == self._value(y, f, p) for f, p in positions)
                   for matched, _, _ in self.items for x, y in matched)
