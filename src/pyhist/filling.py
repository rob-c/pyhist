"""Filling: ROOT's bookkeeping for every entry, done an array at a time.

``TH1::Fill`` is a dozen lines, and every one of them is a promise about the
numbers in the file afterwards: the entry is counted whether or not it lands
on the axis, the bin gets the weight and the sum of squares its square, the
sums of squares come into being at the first weight that is not one, and the
moments - the sums of ``w``, ``w*x``, ``w*x*x`` and the rest - take only what
fell inside the axes. This keeps each of those promises for a whole array at
once, and in the same order ROOT would have met the entries one by one.

The order matters to the last bit. A double sum depends on the order it is
added in, and a sum NumPy is left to itself adds pairwise, which is more
accurate than ROOT and therefore not ROOT; so every running total here is
added up strictly in turn, the way a loop over fills adds it, and a histogram
filled here holds the same doubles one ROOT filled with the same entries. The
bins are added to in turn too, which is what ``numpy.add.at`` does.

What falls outside an axis goes to its flow bin, the upper edge of the last
bin included; a NaN goes to the overflow, because ROOT's ``FindBin`` asks
``!(x < xmax)`` and a NaN is never below anything. Integer storage saturates
as ROOT's does, a bin of a ``TH1C`` stopping at 127 however much more is put
in it, and a weight going into one is cut to a whole number first.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pymaths.contraction import accumulate, accumulate_at, fmuladd

from .booking import NEUTRAL, even_bin

if TYPE_CHECKING:  # pragma: no cover - for the type checker, not for running
    from .hist import Axis, Histogram
    from .profile import Profile

__all__ = [
    "SCALARS",
    "add_to_cells",
    "axis_terms",
    "arrays",
    "count_flow",
    "fill_histogram",
    "fill_profile",
    "fill_profile_one",
    "flow_counted",
    "global_bins",
    "one_values",
    "running",
    "store_cells",
    "total",
]

#: What one fill adds to a running sum: the value itself, ``(w, None)``, or a product whose
#: last factor C++ multiplies in as it adds - ``(w * x, x)`` for ``fTsumwx2 += w*x*x`` - which
#: the compiler fuses into the add where the machine has a fused multiply-add.
Term = tuple[Any, Any]

#: What fills as one number rather than as an array of them: the numbers Python and NumPy
#: give, which fill one entry - a loop over fills is ROOT's own way, and every tutorial's.
SCALARS = (int, float, np.integer, np.floating)

#: How far each integer storage goes before it saturates: ROOT stops one
#: short of the type's most negative value, so a bin never flips sign.
LIMITS = {
    np.dtype(np.int8): 127,
    np.dtype(np.int16): 32767,
    np.dtype(np.int32): 2147483647,
    np.dtype(np.int64): 9223372036854775807,
}

#: The widest step a weight can take into an integer bin: past this it only
#: saturates, and cutting it here keeps the conversion to a whole number defined.
_STEP = float(2**62)


def running(start: float, values: Any) -> float:
    """``start`` with every value added to it in turn, as a loop over fills adds.

    ``numpy.add.accumulate`` is sequential by definition - every partial sum
    is an answer - so its last partial sum is the loop's to the last bit.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if not len(values):
        return float(start)
    return float(np.add.accumulate(np.concatenate(([float(start)], values)))[-1])


def arrays(given: Sequence[Any], weight: Any) -> tuple[list[np.ndarray[Any, Any]], Any]:
    """The coordinates and the weights of the fills, as flat arrays of one length.

    Scalars and arrays mix as NumPy broadcasts them, so one weight goes with
    every entry and one ``x`` with every ``y``. No weight is a weight of one,
    which is what ROOT's ``Fill(x)`` adds - to the last bit, as it happens,
    ``1.0 * x`` being ``x``.
    """
    made = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in given),
        np.asarray(1.0 if weight is None else weight, dtype=np.float64),
    )
    flat = [np.ravel(value) for value in made]
    return flat[:-1], flat[-1]


def global_bins(bins: Sequence[Any], widths: Sequence[int]) -> Any:
    """ROOT's global bin number from one per axis: x runs fastest, flow counted."""
    cell = np.zeros_like(bins[0])
    for found, stride in zip(reversed(bins), reversed(widths), strict=False):
        cell = cell * stride + found
    return cell


def _inside(bins: Sequence[Any], axes: Sequence[Axis]) -> Any:
    """Which fills landed on every axis, rather than in a flow bin of one."""
    inside = np.ones(len(bins[0]), dtype=bool)
    for found, axis in zip(bins, axes, strict=False):
        inside &= (found >= 1) & (found <= axis.nbins)
    return inside


#: Whether a histogram with no flag of its own counts in its moments what fell off its axes,
#: which is not so until :func:`count_flow` says it is.
_FLOW = {"counted": False}

#: A histogram's own ``fStatOverflows`` that says so; ``NEUTRAL`` asks :data:`_FLOW`.
CONSIDER = 1


def count_flow(counted: bool) -> None:
    """Say for every histogram with no flag of its own whether a fill off its axes counts
    in the moments - ``fgStatOverflows`` - from the next fill on."""
    _FLOW["counted"] = bool(counted)


def flow_counted(histogram: Histogram) -> bool:
    """Does this histogram count in its moments what fell off its axes?"""
    own = int(histogram._core.get("fStatOverflows", NEUTRAL))
    return own == CONSIDER or (own == NEUTRAL and _FLOW["counted"])


def _counted(histogram: Histogram, bins: Sequence[Any]) -> Any:
    """Which fills add to the moments: those on every axis, or every one of them."""
    if flow_counted(histogram):
        return np.ones(len(bins[0]), dtype=bool)
    return _inside(bins, histogram.axes)


def _unit_until(weights: Any) -> int:
    """How many fills come before the first whose weight is not one."""
    heavier = np.flatnonzero(weights != 1.0)
    return int(heavier[0]) if len(heavier) else len(weights)


def _steps(weights: Any) -> Any:
    """What each weight adds to an integer bin: ``Int_t(w)``, cut towards zero."""
    return np.trunc(np.clip(np.nan_to_num(weights), -_STEP, _STEP)).astype(np.int64)


def _fill_cells(cells: Any, index: Any, weights: Any) -> None:
    """Add each weight to its bin, in order, the way the storage's ``AddBinContent`` does.

    A float bin adds the weight in its own precision, as a ``TH1F`` adds a
    ``Float_t``. An integer bin saturates, and adding a run of steps of one
    sign saturates where adding them one by one would; only a run of steps of
    both signs, which can leave the limit and come back, is walked in turn.
    """
    if cells.dtype.kind == "f":
        np.add.at(cells, index, weights.astype(cells.dtype))
        return
    steps, top = _steps(weights), LIMITS[cells.dtype]
    if np.all(steps >= 0) or np.all(steps <= 0):
        totals = np.zeros(len(cells), dtype=np.int64)
        np.add.at(totals, index, steps)
        cells[:] = np.clip(cells + totals, -top, top)
        return
    for at, step in zip(index.tolist(), steps.tolist(), strict=False):
        cells[at] = min(max(int(cells[at]) + step, -top), top)


def add_to_cells(cells: Any, values: Any) -> None:
    """Add one value to every bin at once: ``AddBinContent`` for each cell."""
    if cells.dtype.kind == "f":
        cells += np.asarray(values, dtype=np.float64).astype(cells.dtype)
        return
    top = LIMITS[cells.dtype]
    cells[:] = np.clip(cells + _steps(values), -top, top)


def store_cells(cells: Any, values: Any) -> None:
    """Replace every bin at once: ``UpdateBinContent``, converting as C++ converts.

    An integer storage takes the whole number towards zero, kept inside what
    the type holds rather than wrapped round it.
    """
    values = np.asarray(values, dtype=np.float64)
    if cells.dtype.kind == "f":
        cells[:] = values.astype(cells.dtype)
        return
    top = LIMITS[cells.dtype]
    cells[:] = np.clip(_steps(values), -top, top)


def axis_terms(weights: Any, coordinates: Sequence[Any]) -> list[tuple[str, Term]]:
    """The moments one set of fills adds to, with what each fill adds to it.

    Each product is formed in ROOT's order - ``w*x*x`` is ``(w*x)*x`` - and its last
    factor kept apart (see :data:`Term`), so it is added as ROOT's compiled ``+=`` adds it.
    """
    letters = "xyz"
    terms: list[tuple[str, Term]] = [("fTsumw", (weights, None)), ("fTsumw2", (weights, weights))]
    for letter, value in zip(letters, coordinates, strict=False):
        terms += [
            (f"fTsumw{letter}", (weights, value)),
            (f"fTsumw{letter}2", (weights * value, value)),
        ]
    for first in range(len(coordinates)):
        for second in range(first + 1, len(coordinates)):
            product = (weights * coordinates[first], coordinates[second])
            terms.append((f"fTsumw{letters[first]}{letters[second]}", product))
    return terms


def total(start: float, term: Term) -> float:
    """``start`` with every fill's :data:`Term` added to it in turn, as ROOT's loop adds them."""
    heads, lasts = term
    return running(start, heads) if lasts is None else accumulate(float(start), heads, lasts)


def _add_moments(homes: dict[str, dict[str, Any]], terms: list[tuple[str, Term]]) -> None:
    for name, term in terms:
        home = homes[name]
        home[name] = total(home[name], term)


def fill_histogram(histogram: Histogram, coordinates: Sequence[Any], weights: Any) -> None:
    """``TH1::Fill``, ``TH2::Fill`` or ``TH3::Fill`` for every entry, in order."""
    bins = [axis.find_bin(value) for axis, value in zip(histogram.axes, coordinates, strict=False)]
    cells = global_bins(bins, histogram._widths)
    inside = _counted(histogram, bins)
    split = len(weights) if histogram._sumw2() is not None else _unit_until(weights)
    for part in (slice(0, split), slice(split, None)):
        if part.start == split and split < len(weights):
            histogram._ensure_sumw2()  # before the first weight that is not one
        _histogram_part(histogram, cells[part], weights[part], coordinates, inside, part)


def _histogram_part(
    histogram: Histogram,
    cells: Any,
    weights: Any,
    coordinates: Sequence[Any],
    inside: Any,
    part: slice,
) -> None:
    core = histogram._core
    core["fEntries"] = float(core["fEntries"]) + len(cells)
    _fill_cells(histogram._cells(), cells, weights)
    squares = histogram._sumw2()
    if squares is not None:
        accumulate_at(squares, cells, weights, weights)
    kept = inside[part]
    placed = [value[part] for value in coordinates]
    if not kept.all():
        weights, placed = weights[kept], [value[kept] for value in placed]
    _add_moments(histogram._moment_homes(), axis_terms(weights, placed))


def one_bin(axis: Axis, x: float) -> int:
    """:meth:`~.hist.Axis.find_bin` of one number, worked out the same way without NumPy."""
    if not x < axis.high:  # the overflow, the upper edge and a NaN with it
        return axis.nbins + 1
    if x < axis.low:
        return 0
    if axis.even:
        return even_bin(axis.nbins, axis.low, axis.high, x)
    return bisect.bisect_right(axis._edges, x)


def _global_one(bins: Sequence[int], widths: Sequence[int]) -> int:
    """:func:`global_bins` of one entry's bins, in plain integers."""
    cell = 0
    for found, stride in zip(reversed(bins), reversed(widths), strict=False):
        cell = cell * stride + found
    return cell


def _add_one_cell(cells: Any, cell: int, weight: float) -> None:
    """One weight added to one bin as :func:`_fill_cells` adds it: in a float bin's own
    precision, or as ``Int_t(w)`` into an integer bin, which saturates."""
    if cells.dtype.kind == "f":
        cells[cell] += cells.dtype.type(weight)
        return
    step = math.trunc(min(max(0.0 if weight != weight else weight, -_STEP), _STEP))
    top = LIMITS[cells.dtype]
    cells[cell] = min(max(int(cells[cell]) + step, -top), top)


def fill_one(histogram: Histogram, coordinates: Sequence[float], weight: float) -> int:
    """``TH1::Fill`` of one entry, in plain floats - the same doubles :func:`fill_histogram`
    adds, without the cost of arrays of one; the global bin it went to comes back."""
    bins: list[int] = []
    inside = True  # on every axis, rather than in a flow bin of one
    for axis, x in zip(histogram.axes, coordinates, strict=False):
        found = one_bin(axis, x)
        bins.append(found)
        inside = inside and 1 <= found <= axis.nbins
    cell = bins[0] if len(bins) == 1 else _global_one(bins, histogram._widths)
    cells = histogram._cells()
    squares = histogram._sumw2()
    if weight != 1.0 and squares is None:
        squares = histogram._ensure_sumw2()  # before the first weight that is not one
    core = histogram._core
    core["fEntries"] = float(core["fEntries"]) + 1
    _add_one_cell(cells, cell, weight)
    if squares is not None:
        squares[cell] = fmuladd(weight, weight, float(squares[cell]))
    if inside or flow_counted(histogram):
        _add_one_terms(histogram._moment_terms(), weight, coordinates)
    return cell


def _add_one_terms(
    terms: Sequence[tuple[dict[str, Any], str]], weight: float, coordinates: Sequence[float]
) -> None:
    """:func:`one_terms` added to the moments each belongs to, without the list of them.

    The same values in the same order as :func:`one_terms` and :func:`_add_one` together,
    which is what an entry of a column adds; a loop of fills asks for it a million times
    over, and both the list of pairs and the homes looked up by name cost more than the
    additions do.
    """
    for (home, name), (head, last) in zip(terms, one_values(weight, coordinates), strict=True):
        home[name] = float(home[name]) + head if last is None else fmuladd(head, last, home[name])


def one_values(weight: float, coordinates: Sequence[float]) -> list[Term]:
    """What one entry adds to each moment, in :func:`one_terms`' order."""
    values: list[Term] = [(weight, None), (weight, weight)]
    for value in coordinates:
        values += [(weight, value), (weight * value, value)]
    for first in range(len(coordinates)):
        for second in range(first + 1, len(coordinates)):
            values.append((weight * coordinates[first], coordinates[second]))
    return values


def _add_one(homes: dict[str, dict[str, Any]], terms: list[tuple[str, Term]]) -> None:
    """One entry's terms, each added to its moment where the class keeps it."""
    for name, (head, last) in terms:
        found = float(homes[name][name])
        homes[name][name] = found + head if last is None else fmuladd(head, last, found)


def _one_names(count: int) -> list[str]:
    """The moments an entry of ``count`` coordinates adds to, in :func:`one_terms`' order."""
    letters = "xyz"[:count]
    names = ["fTsumw", "fTsumw2"]
    for letter in letters:
        names += [f"fTsumw{letter}", f"fTsumw{letter}2"]
    for first in range(count):
        names += [f"fTsumw{letters[first]}{letters[second]}" for second in range(first + 1, count)]
    return names


#: :func:`_one_names` for one, two and three coordinates, worked out once.
ONE_NAMES = {count: _one_names(count) for count in (1, 2, 3)}


def one_terms(weight: float, coordinates: Sequence[float]) -> list[tuple[str, Term]]:
    """:func:`axis_terms` for one entry: what it adds to each moment, in ROOT's order."""
    names = ONE_NAMES.get(len(coordinates)) or _one_names(len(coordinates))
    return list(zip(names, one_values(weight, coordinates), strict=True))


def fill_profile(profile: Profile, coordinates: Sequence[Any], values: Any, weights: Any) -> None:
    """``TProfile::Fill`` and its two- and three-dimensional kin, for every entry.

    A profile given a range for what it averages drops a value outside it -
    or a NaN - before counting it at all, as ROOT does.
    """
    low, high = profile._value_range()
    if low != high:
        kept = ~((values < low) | (values > high) | np.isnan(values))
        coordinates = [value[kept] for value in coordinates]
        values, weights = values[kept], weights[kept]
    bins = [axis.find_bin(value) for axis, value in zip(profile.axes, coordinates, strict=False)]
    cells = global_bins(bins, profile._widths)
    inside = _counted(profile, bins)
    split = len(weights) if profile._bin_sumw2() is not None else _unit_until(weights)
    for part in (slice(0, split), slice(split, None)):
        if part.start == split and split < len(weights):
            profile._ensure_sumw2()  # before the first weight that is not one
        _profile_part(profile, cells[part], values[part], weights[part], coordinates, inside, part)


def fill_profile_one(
    profile: Profile, coordinates: Sequence[float], value: float, weight: float
) -> int:
    """``TProfile::Fill`` of one entry, in plain floats - the global bin it went to.

    The same sums :func:`fill_profile` adds for an entry of its own, in the order it adds
    them, without the cost of arrays of one - which for a profile filled in a loop, as
    ROOT's own tests fill one, was seven times what the arithmetic costs. A value outside
    the range the profile was booked with, or a NaN, is counted nowhere, as ROOT drops it
    before counting it at all.
    """
    bins = [one_bin(axis, x) for axis, x in zip(profile.axes, coordinates, strict=False)]
    cell = _global_one(bins, profile._widths)
    if not _counted_value(profile, value):
        return cell
    _profile_sums(profile, cell, weight, value)
    on = all(1 <= found <= axis.nbins for found, axis in zip(bins, profile.axes, strict=False))
    if on or flow_counted(profile):
        _profile_moments(profile, coordinates, weight, value)
    return cell


def _counted_value(profile: Profile, value: float) -> bool:
    """Does the profile count this value, or is it outside the range it was booked with?"""
    low, high = profile._value_range()
    return low == high or low <= value <= high


def _profile_sums(profile: Profile, cell: int, weight: float, value: float) -> None:
    """What one entry adds to a bin: its sums, the count of them and the weight."""

    squares = profile._bin_sumw2()
    if squares is None and weight != 1.0:
        squares = profile._ensure_sumw2()  # before the first weight that is not one
    core = profile._core
    core["fEntries"] = float(core["fEntries"]) + 1
    _add_one_cell(profile._cells(), cell, weight * value)
    value_squares = profile._value_squares()
    value_squares[cell] = fmuladd(weight * value, value, float(value_squares[cell]))
    if squares is not None:
        squares[cell] = fmuladd(weight, weight, float(squares[cell]))
    _add_one_cell(profile._bin_weights(), cell, weight)


def _profile_moments(
    profile: Profile, coordinates: Sequence[float], weight: float, value: float
) -> None:
    """What one entry inside every axis adds to the profile's moments."""
    letter = profile._value_letter()
    terms = one_terms(weight, coordinates)
    terms += [(f"fTsumw{letter}", (weight, value)), (f"fTsumw{letter}2", (weight * value, value))]
    _add_one(profile._moment_homes(), terms)


def _profile_part(
    profile: Profile,
    cells: Any,
    values: Any,
    weights: Any,
    coordinates: Sequence[Any],
    inside: Any,
    part: slice,
) -> None:
    core = profile._core
    core["fEntries"] = float(core["fEntries"]) + len(cells)
    np.add.at(profile._cells(), cells, weights * values)
    accumulate_at(profile._value_squares(), cells, weights * values, values)
    squares = profile._bin_sumw2()
    if squares is not None:
        accumulate_at(squares, cells, weights, weights)
    np.add.at(profile._bin_weights(), cells, weights)
    kept = inside[part]
    placed = [value[part][kept] for value in coordinates]
    heavy, averaged = weights[kept], values[kept]
    letter = profile._value_letter()
    terms = axis_terms(heavy, placed)
    terms += [
        (f"fTsumw{letter}", (heavy, averaged)),
        (f"fTsumw{letter}2", (heavy * averaged, averaged)),
    ]
    _add_moments(profile._moment_homes(), terms)
