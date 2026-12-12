"""Reshaping: ROOT's ``Rebin``, ``Rebin2D``, projections and profiles of a histogram.

Merging bins, summing a histogram along an axis and averaging it along one
are each a few lines of arithmetic and a page of bookkeeping: where what fell
off an axis goes when the axis changes, when the running sums of the old
histogram still describe the new one and when they have to be made again, and
how many entries the result says it has. Each function here keeps ROOT's
bookkeeping, and makes a new histogram rather than changing the one it was
given.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd

from . import errors as _errors
from .arithmetic import copied, put_statistics, reset_statistics
from .booking import Binning, axis_members, binning, even_edge
from .filling import running, store_cells
from .fillrandom import bin_edges
from .moments import effective_entries, statistics

if TYPE_CHECKING:  # pragma: no cover - for the type checker, not for running
    from .hist import Axis, Histogram
    from .profile import Profile

__all__ = ["profiled", "projection", "rebinned"]

#: How near a projection's total must come to the histogram's own total
#: weight for ROOT to keep the running sums: closer for doubles than floats.
MATCH = {"TArrayF": 1e-6}
MATCH_DOUBLE = 1e-12


def _counting(histogram: Histogram, what: str) -> None:
    if histogram.kind == "MEAN":
        raise _errors.unsupported_error(
            f"{what} {histogram.name!r} is not offered: it is a profile, whose bins are means, "
            f"and ROOT does that for a profile a way of its own"
        )


def _new_axis(histogram: Histogram, letter: str, axis: Binning) -> None:
    """Rebuild one ``TAxis`` of ``histogram``'s members for a new binning, title kept."""
    old = histogram._core[f"f{letter}axis"]
    made = axis_members(old["TNamed"]["fName"], axis.nbins, axis.low, axis.high, axis.stored)
    made["TNamed"]["fTitle"] = old["TNamed"]["fTitle"]
    made["TAttAxis"] = dict(old["TAttAxis"])
    histogram._core[f"f{letter}axis"] = made


def _rebuilt(histogram: Histogram, axes: Sequence[Binning], name: str | None) -> Histogram:
    """A copy of ``histogram`` on new axes, its bins and squares resized and empty."""
    made = copied(histogram, name)
    for letter, axis in zip("XYZ", axes, strict=False):
        _new_axis(made, letter, axis)
    cells = math.prod(axis.nbins + 2 for axis in axes)
    made._core["fNcells"] = cells
    made._home[made._key] = np.zeros(cells, dtype=made._cells().dtype)
    if histogram._sumw2() is not None:
        made._core["fSumw2"] = np.zeros(cells)
    return type(histogram)(made.classname, made.members)


# -- Rebin ------------------------------------------------------------------


def _grouped(axis: Axis, group: int, uneven: bool = False) -> tuple[Binning, bool]:
    """The axis ``Rebin(group)`` makes, and whether bins fell off its end into the overflow.

    An uneven axis keeps every edge it lands on, and so does an even one when
    ``uneven`` says so - as ``Rebin2D`` makes both axes uneven when either is.
    """
    if not isinstance(group, (int, np.integer)) or not 1 <= group <= axis.nbins:
        raise ValueError(
            f"a group of {group!r} bins does not rebin an axis of {axis.nbins}: give a whole "
            f"number from 1 to {axis.nbins}"
        )
    count = axis.nbins // int(group)
    dropped = count * group != axis.nbins
    if uneven or not axis.even:
        edges = np.array([_low_edge(axis, 1 + step * int(group)) for step in range(count + 1)])
        return Binning(count, float(edges[0]), float(edges[-1]), edges), dropped
    high = _low_edge(axis, count * int(group) + 1) if dropped else axis.high
    return Binning(count, axis.low, high, np.zeros(0)), dropped


def _low_edge(axis: Axis, bin: int) -> float:
    """``TAxis::GetBinLowEdge``, which works an edge past the last one out as if even."""
    if not axis.even and 0 < bin <= axis.nbins:
        return float(axis.edges()[bin - 1])
    return even_edge(axis.nbins, axis.low, axis.high, bin - 1)


def _subset(axis: Axis, edges: Any) -> Binning:
    """The axis ``Rebin`` given edges makes, refusing any edge the old axis lacks."""
    made = binning(np.asarray(edges, dtype=np.float64))
    old = axis.edges()
    stray = [float(edge) for edge in made.stored if edge not in old]
    if stray:
        raise ValueError(
            f"rebinning onto new edges can only merge bins, never split one: "
            f"{stray[0]:g} is not an edge of the axis, which runs from {axis.low:g} to "
            f"{axis.high:g} in {axis.nbins} bins"
        )
    return made


def rebinned(histogram: Histogram, groups: Sequence[Any], name: str | None) -> Histogram:
    """``TH1::Rebin`` and ``TH2::Rebin2D``: neighbouring bins merged into one."""
    _counting(histogram, "rebinning")
    count = len(histogram.axes)
    if count == 1 and len(groups) == 1 and np.ndim(groups[0]) == 1:
        made = _subset(histogram.axes[0], groups[0])
        return _rebin_1d(histogram, made, histogram.axes[0].nbins, False, name)
    if len(groups) != count:
        raise ValueError(
            f"{histogram.name!r} has {count} axes, and rebinning takes one group per axis - "
            f"or, for one axis, the new edges"
        )
    if count == 1:
        axis, dropped = _grouped(histogram.axes[0], groups[0])
        return _rebin_1d(histogram, axis, int(groups[0]), dropped, name)
    return _rebin_blocks(histogram, [int(group) for group in groups], name)


def _rebin_1d(
    histogram: Histogram, axis: Binning, group: int, dropped: bool, name: str | None
) -> Histogram:
    """``TH1::Rebin``, bin by bin as ROOT walks it.

    A new bin takes old bins in turn until one's centre passes its upper
    edge; the underflow takes every old bin before the new axis starts, and
    the overflow every one after it ends.
    """
    errors = histogram._bin_errors() if histogram._sumw2() is not None else None
    found, entries = statistics(histogram), histogram.entries
    made = _rebuilt(histogram, [axis], name)
    parts = _parts(histogram.axes[0], made.axes[0].edges(), group)
    contents = histogram._bins.astype(np.float64)
    gathered = [_gathered(contents, errors, part) for part in parts]
    sums, squares = (np.array(column) for column in zip(*gathered, strict=False))
    _finish(made, sums, squares, errors is not None)
    _kept_statistics(made, found, entries, dropped)
    return made


def _parts(old: Axis, new: np.ndarray[Any, Any], group: int) -> list[slice]:
    """Which old bins each new bin takes, the underflow first and the overflow last.

    ROOT starts at the first old bin whose centre is past the new low edge;
    a new bin then takes up to ``group`` old ones in turn, stopping at one
    whose centre is past its upper edge. What is before the start goes to
    the underflow, and what is left at the end to the overflow.
    """
    centres = old.root_centers()
    start = 1
    while start <= old.nbins and centres[start] < new[0]:
        start += 1
    parts, at = [slice(0, start)], start
    for upper in new[1:]:
        taken = 0
        while taken < group and at + taken <= old.nbins and centres[at + taken] <= upper:
            taken += 1
        parts.append(slice(at, at + taken))
        at += taken
    return [*parts, slice(at, old.nbins + 2)]


def _kept_statistics(made: Histogram, found: list[float], entries: float, dropped: bool) -> None:
    """The entries and running sums a rebinned histogram keeps from the old one.

    When bins went to the overflow the old sums describe what is no longer on
    the axis, and ROOT leaves the total weight at zero, so they are made from
    the bins when next asked for.
    """
    made._core["fEntries"] = entries
    if dropped:
        made._moment_homes()["fTsumw"]["fTsumw"] = 0.0
    else:
        put_statistics(made, found)


def _gathered(contents: Any, errors: Any, part: slice) -> tuple[float, float]:
    """The sum of some old bins, and the sum of their errors squared, in turn."""
    total = running(0.0, contents[part])
    if errors is None:
        return total, 0.0
    return total, running(0.0, errors[part] * errors[part])


def _finish(made: Histogram, sums: Any, squares: Any, weighted: bool) -> None:
    """Set the new bins with ``SetBinContent`` and their errors with ``SetBinError``.

    An error set is squared back from its root, as ROOT's ``SetBinError``
    squares it, so the squares are ROOT's to the bit.
    """
    store_cells(made._cells(), sums)
    if weighted:
        made._ensure_sumw2()[:] = np.sqrt(squares) ** 2


def _rebin_blocks(histogram: Histogram, groups: list[int], name: str | None) -> Histogram:
    """``TH2::Rebin2D`` and ``TH3::Rebin3D``: blocks of bins merged, the flow and the
    leftovers kept in the flow."""
    uneven = not all(axis.even for axis in histogram.axes)
    made_axes, dropped = zip(
        *(
            _grouped(axis, group, uneven)
            for axis, group in zip(histogram.axes, groups, strict=False)
        ),
        strict=False,
    )
    shape = tuple(axis.nbins + 2 for axis in histogram.axes)
    maps = [
        _bin_map(axis.nbins, group, new.nbins)
        for axis, group, new in zip(histogram.axes, groups, made_axes, strict=False)
    ]
    found, entries = statistics(histogram), histogram.entries
    made = _rebuilt(histogram, list(made_axes), name)
    order = _new_bins(maps, made_axes)
    sums = np.zeros(math.prod(axis.nbins + 2 for axis in made_axes))
    np.add.at(sums, order, histogram._bins.astype(np.float64)[: math.prod(shape)])
    squares = np.zeros_like(sums)
    weighted = histogram._sumw2() is not None
    if weighted:
        np.add.at(squares, order, histogram._variance_cells()[: math.prod(shape)])
    store_cells(made._cells(), sums)
    if weighted:
        made._ensure_sumw2()[:] = squares
    _kept_statistics(made, found, entries, any(dropped))
    return made


def _new_bins(maps: list[Any], axes: Sequence[Binning]) -> Any:
    """The new global bin of every old bin, in the old bins' order: each axis' map of old
    bins to new ones, x running fastest."""
    target = np.zeros([len(each) for each in maps], dtype=np.int64)
    stride = 1
    for at, (each, axis) in enumerate(zip(maps, axes, strict=True)):
        shape = [1] * len(maps)
        shape[at] = len(each)
        target = target + stride * np.reshape(each, shape)
        stride *= axis.nbins + 2
    return target.ravel(order="F")


def _bin_map(nbins: int, group: int, count: int) -> Any:
    """Which new bin each old one goes to: groups in order, the rest to the overflow."""
    old = np.arange(nbins + 2)
    mapped = np.where(old == 0, 0, 1 + (old - 1) // group)
    return np.where(old > count * group, count + 1, mapped)


# -- projections ------------------------------------------------------------


def _letters(histogram: Histogram, axes: str) -> list[int]:
    letters = "xyz"[: len(histogram.axes)]
    picked = [letters.find(letter) for letter in axes.lower()]
    if not 1 <= len(picked) < len(letters) or -1 in picked or len(set(picked)) != len(picked):
        raise ValueError(
            f"{axes!r} is not a projection of {histogram.name!r}, whose axes are "
            f"{', '.join(letters)}: name fewer of them than it has, each once"
        )
    return picked


def _own_range(axis: Axis) -> tuple[int, int] | None:
    """The first and last bin of the range set on an axis, as a projection reads it.

    The range bit set by hand leaves both at zero, which ROOT's projections take as every bin.
    """
    return (1, axis.nbins) if axis.range == (0, 0) else axis.range


def _sum_range(axis: Axis, given: Any, flow: tuple[bool, bool] = (True, True)) -> tuple[int, int]:
    """The bins of a summed-out axis, as ROOT's projections take them.

    With none asked for it is the range set on the axis, as ``TH2::DoProjection`` and
    ``TH3::Project3D`` read it; and with no range every bin, the flow at each end too unless
    ``flow`` leaves that end out. Bins asked for are the ones summed, a last one below zero or
    past the overflow being the overflow. A last one before the first is the range set on the
    axis too, and with no range set it is what it says: no bin at all.
    """
    own = _own_range(axis)
    if given is None:
        return own or (1 - int(flow[0]), axis.nbins + int(flow[1]))
    first, last = int(given[0]), int(given[1])
    if last < first and own is not None:
        return own
    over = axis.nbins + 1
    return max(first, 0), last if 0 <= last <= over else over


def _window(histogram: Histogram, axis: int) -> tuple[int, int] | None:
    """The bins of a kept axis that a projection fills: those of its range, if it has one.

    ROOT holds the range inside the axis (ROOT-8781), so the flow bins are never among them,
    and a range of nothing but a flow bin leaves no bin to make a histogram of.
    """
    held = histogram.axes[axis]
    own = _own_range(held)
    if own is None:
        return None
    first, last = max(own[0], 1), min(own[1], held.nbins)
    if last < first:
        raise _errors.unsupported_error(
            f"projecting {histogram.name!r} along {'xyz'[axis]} is not offered while the range "
            f"set on that axis, bins {own[0]} to {own[1]}, holds none of its {held.nbins} bins: "
            f"set a range that holds one, or take the range off"
        )
    return first, last


def _windowed(values: Any, position: int, window: tuple[int, int], original: bool) -> Any:
    """``values`` with only the window's bins along one axis, everything else there empty.

    The axis keeps its length when the made histogram keeps the ``original`` axis, and is
    otherwise the window's bins between two empty flow bins.
    """
    first, last = window
    inside = np.take(values, range(first, last + 1), axis=position)
    pad = [(0, 0)] * values.ndim
    pad[position] = (first, values.shape[position] - 1 - last) if original else (1, 1)
    return np.pad(inside, pad)


def _taken(
    histogram: Histogram,
    kept: list[int],
    cuts: dict[int, tuple[int, int]],
    windows: dict[int, tuple[int, int]],
    original: bool,
) -> tuple[Any, Any]:
    """The projection's bins and their squared errors, in the order ``kept`` has the axes."""
    summed = list(cuts)
    cut = tuple(
        slice(cuts[axis][0], cuts[axis][1] + 1) if axis in cuts else slice(None)
        for axis in range(len(histogram.axes))
    )
    sums = _summed(histogram.values(flow=True).astype(np.float64)[cut], summed, kept)
    squares = _summed_squares(histogram.errors(flow=True)[cut], summed, kept)
    for position, axis in enumerate(kept):
        if axis in windows:
            sums = _windowed(sums, position, windows[axis], original)
            squares = _windowed(squares, position, windows[axis], original)
    return sums, squares


def projection(
    histogram: Histogram,
    axes: str,
    name: str | None,
    ranges: Mapping[str, Any] | None,
    *,
    flow: tuple[bool, bool] = (True, True),
    original: bool = False,
    errors: bool = False,
) -> Histogram:
    """``ProjectionX``, ``ProjectionY`` and ``Project3D``: a histogram summed over axes.

    ``axes`` names what is kept, in the order the result has them - ``"x"``,
    or ``"xy"`` for a ``TH2D`` of x against y - and every other axis is
    summed over: the bins ``ranges`` gives it by ROOT's first and last bin
    numbers, else the range set on it, else all of it, flow bins too (but
    for an end ``flow`` leaves out, ROOT's ``NUF`` and ``NOF``).

    A kept axis with a range set on it is taken within the range, as ROOT
    takes it: nothing outside is filled, and the new axis is those bins
    alone unless ``original`` keeps the whole of it. ``errors`` keeps the
    squared errors in a histogram that had none, ROOT's option ``e``.

    Whether the running sums and the entries carry over is ROOT's to say,
    and it says it differently for two axes and for three (see
    :func:`_carried`); otherwise they are made as ROOT makes them.
    """
    _counting(histogram, "projecting")
    kept = _letters(histogram, axes)
    bounds = dict(ranges or {})
    cuts = {
        axis: _sum_range(histogram.axes[axis], bounds.get("xyz"[axis]), flow)
        for axis in range(len(histogram.axes))
        if axis not in kept
    }
    windows = {axis: found for axis in kept if (found := _window(histogram, axis)) is not None}
    sums, squares = _taken(histogram, kept, cuts, windows, original)
    made = _projected(histogram, kept, axes, name, None if original else windows)
    weighted = errors or histogram._sumw2() is not None
    _finish(made, sums.ravel(order="F"), squares.ravel(order="F"), weighted)
    total = running(0.0, sums.ravel())
    reuse, whole = _carried(histogram, cuts, flow, total)
    _projected_statistics(histogram, made, kept, reuse, whole, total)
    return made


def _carried(
    histogram: Histogram, cuts: dict[int, tuple[int, int]], flow: tuple[bool, bool], total: float
) -> tuple[bool, bool]:
    """Whether a projection keeps the histogram's running sums, and its entries with them.

    ROOT has two rules. ``TH2::DoProjection`` keeps the sums when the other axis was summed
    over all its bins and none of its flow, or when the total comes out as the histogram's
    own; and the entries only when the flow was summed too. ``TH3::DoProject1D`` and
    ``DoProject2D`` keep the sums only when the total comes out the same, and the entries
    with them unless the caller left a flow bin out.
    """
    matched = _matches(histogram, total)
    if len(histogram.axes) == 3:
        return matched, matched and all(flow)
    carried = matched or _spans(histogram, cuts, False)
    return carried, carried and _spans(histogram, cuts, True)


def _spans(histogram: Histogram, cuts: dict[int, tuple[int, int]], flow: bool) -> bool:
    """Whether every summed axis was summed over all its bins - and its flow, or none of it."""
    extra = 1 if flow else 0
    return all(
        bounds == (1 - extra, histogram.axes[axis].nbins + extra) for axis, bounds in cuts.items()
    )


def _summed(values: Any, summed: list[int], kept: list[int]) -> Any:
    """Values summed over some axes in turn, what is left in the order ``kept`` asks for.

    ROOT sums a projection's bins one at a time, the summed axes nested in
    their own order, so this does too rather than let NumPy add pairwise.
    """
    moved = values.transpose([*kept, *summed])
    flat = moved.reshape(*moved.shape[: len(kept)], math.prod(moved.shape[len(kept) :]))
    if not flat.shape[-1]:  # a range of no bins
        return np.zeros(flat.shape[:-1])
    return np.add.accumulate(flat, axis=-1)[..., -1]


def _summed_squares(errors: Any, summed: list[int], kept: list[int]) -> Any:
    """Each output bin's ``err2 += exy*exy``, fused at every step where ROOT's compiler fuses.

    The steps are taken for all the output bins at once, or the bins one at a time, whichever
    is the fewer turns of a Python loop.
    """
    moved = errors.transpose([*kept, *summed])
    shape = moved.shape[: len(kept)]
    flat = moved.reshape(math.prod(shape), math.prod(moved.shape[len(kept) :]))
    if flat.shape[1] > flat.shape[0]:
        found = np.array([accumulate(0.0, row, row) for row in flat])
    else:
        found = np.zeros(len(flat))
        for step in flat.T:
            found = fmuladd(step, step, found)
    return found.reshape(shape)


def _matches(histogram: Histogram, total: float) -> bool:
    weight = float(histogram._moment_homes()["fTsumw"]["fTsumw"])
    near = MATCH.get(histogram._key, MATCH_DOUBLE)
    return weight != 0 and abs(weight - total) < abs(weight) * near


def _projected(
    histogram: Histogram,
    kept: list[int],
    axes: str,
    name: str | None,
    windows: dict[int, tuple[int, int]] | None,
) -> Histogram:
    """The empty ``TH1D`` or ``TH2D`` a projection fills: on the kept axes as they are when
    there are no ``windows``, else on the bins of each one's window, or on all it has."""
    from .hist import Histogram

    suffix = f"_p{axes}" if len(histogram.axes) == 2 else f"_{axes}"
    specs = [
        _whole(histogram.axes[axis])
        if windows is None
        else _spec(histogram.axes[axis], windows.get(axis))
        for axis in kept
    ]
    labels = [histogram.axes[axis].title for axis in kept]
    made = Histogram.book(
        name or histogram.name + suffix, *specs, title=histogram.title, labels=labels
    )
    _keep_labels(made, histogram, kept, windows)
    return made


def _keep_labels(
    made: Histogram,
    source: Histogram,
    kept: list[int],
    windows: Mapping[int, tuple[int, int]] | None = None,
) -> None:
    """The kept axes' bin labels, which ROOT's ``DoProjection`` copies with the axis.

    A label is a name for a bin rather than a number in it, so a projection that dropped the
    labels would rename every bin of the histogram it makes; ROOT keeps them, and so does this.
    On an axis cut to a window each label stays with its bin, which is numbered from the
    window's first, and the labels of the bins left out go with them.
    """
    core = made._core
    for position, axis in enumerate(kept):
        first, last = (windows or {}).get(axis, (1, source.axes[axis].nbins))
        labels = {
            str(bin - first + 1): label
            for bin, label in source.axes[axis].labels.items()
            if first <= bin <= last
        }
        if labels:
            core[f"f{'XYZ'[position]}axis"]["_labels"] = labels


def _whole(axis: Axis) -> Any:
    """A kept axis booked again as it is, between its own limits: ROOT's option ``o``."""
    return (axis.nbins, axis.low, axis.high) if axis.even else axis.edges()


def _spec(axis: Axis, window: tuple[int, int] | None = None) -> Any:
    """How a kept axis is booked again: over the bins of its window, or over all of them.

    The ends are ``GetBinLowEdge`` of the first bin and ``GetBinUpEdge`` of the last, which is
    where ROOT's ``DoProjection``, ``DoProfile`` and ``DoProject1D`` take them from even with
    no range set: the new axis' limit can then be a bit away from the old one's.
    """
    first, last = window or (1, axis.nbins)
    if not axis.even:
        return axis.edges()[first - 1 : last + 1]
    low, up, _width = bin_edges(axis, [first, last])
    return (last - first + 1, float(low[0]), float(up[1]))


def _projected_statistics(
    histogram: Histogram, made: Histogram, kept: list[int], reuse: bool, whole: bool, total: float
) -> None:
    """The running sums and entries of a projection, by ROOT's ``DoProjection`` rules.

    Sums that do not carry over are made from the bins: at once for a histogram of three
    axes, whose ``DoProject1D`` and ``DoProject2D`` call ``ResetStats``, and when next asked
    for one of two, whose ``DoProjection`` leaves them as ``SetBinContent`` did. The entries
    that do not carry over are the total rounded - the effective entries rounded for a
    ``TH2D`` out of three axes - or the effective entries themselves where errors are kept.
    """
    if reuse:
        found = statistics(histogram)
        letters = "xyz"
        names = ["fTsumw", "fTsumw2"]
        for axis in kept:
            names += [f"fTsumw{letters[axis]}", f"fTsumw{letters[axis]}2"]
        if len(kept) == 2:
            pair = "".join(sorted(letters[axis] for axis in kept))
            names.append(f"fTsumw{pair}")
        order = histogram._moment_names()
        put_statistics(made, [found[order.index(name)] for name in names])
    elif len(histogram.axes) == 3:
        reset_statistics(made)
    else:
        # What ROOT's SetBinContent leaves: one entry per bin set, no total
        # weight, and so running sums made from the bins when asked for.
        made._core["fEntries"] = float(len(made._bins))
        made._moment_homes()["fTsumw"]["fTsumw"] = 0.0
    if reuse and whole:
        made._core["fEntries"] = histogram.entries
    elif made._sumw2() is not None:
        made._core["fEntries"] = effective_entries(made)
    elif len(kept) == 2:
        made._core["fEntries"] = math.floor(effective_entries(made) + 0.5)
    else:
        made._core["fEntries"] = math.floor(total + 0.5)


# -- profiles ---------------------------------------------------------------


def profiled(histogram: Histogram, along: int, name: str | None, bounds: Any) -> Profile:
    """``TH2::ProfileX`` and ``ProfileY``: the mean of one axis in each bin of the other.

    Every bin's content is filled into the profile as the weight of its
    centre, so the profile's mean is the histogram's own mean along that
    axis, bin by bin; the flow bins of the axis kept are filled too, and of
    the axis averaged only the range asked for, all of its bins by default.
    """
    from .profile import Profile

    if len(histogram.axes) != 2 or histogram.kind == "MEAN":
        raise ValueError(
            f"a profile is made from a two-dimensional histogram, and {histogram.name!r} is not one"
        )
    out, inner = histogram.axes[along], histogram.axes[1 - along]
    first, last = _profile_range(inner, bounds)
    suffix = "_pfx" if along == 0 else "_pfy"
    made = Profile.book(
        name or histogram.name + suffix, _spec(out), title=histogram.title, labels=[out.title]
    )
    _keep_labels(made, histogram, [along])
    grid = histogram.values(flow=True).astype(np.float64)
    if along == 1:
        grid = grid.T
    block = grid[:, first : last + 1]
    rows = np.repeat(np.arange(out.nbins + 2), block.shape[1])
    columns = np.tile(np.arange(first, last + 1), out.nbins + 2)
    weights = block.ravel()
    filled = weights != 0
    xs = out.root_centers()[rows[filled]]
    ys = inner.root_centers()[columns[filled]]
    weighted = histogram._sumw2() is not None
    if weighted:
        made._ensure_sumw2()
    made.fill(xs, ys, weight=weights[filled])
    if weighted:
        # ROOT fills with the content as the weight and then overwrites the
        # squares of weights with the histogram's own, bin by bin in turn.
        origin = _origin(histogram, along, rows[filled], columns[filled])
        target = made._ensure_sumw2()
        target[:] = 0.0
        np.add.at(target, made.axes[0].find_bin(xs), histogram._variance_cells()[origin])
    else:
        # A histogram of counts fills with ``kIsNotW`` set: the contents are
        # weights, but the profile keeps no squares of them, so each bin's
        # effective entries are its entries - the counts - as in ROOT.
        made._drop_sumw2()
    reset_statistics(made)
    made._core["fEntries"] = effective_entries(made)
    return made


def _profile_range(axis: Axis, bounds: Any) -> tuple[int, int]:
    """The bins a profile averages over, clamped the way ``DoProfile`` clamps them: those of
    the range set on the axis when the last asked for, or left unsaid, is before the first."""
    first, last = (1, -1) if bounds is None else (int(bound) for bound in bounds)
    own = _own_range(axis)
    if last < first and own is not None:
        return own
    if first < 0:
        first = 1
    if last < 0 or last > axis.nbins + 1:
        last = axis.nbins
    return first, last


def _origin(histogram: Histogram, along: int, rows: Any, columns: Any) -> Any:
    """The global bin in ``histogram`` of each (kept, averaged) pair of bin numbers."""
    width = histogram.axes[0].nbins + 2
    x, y = (rows, columns) if along == 0 else (columns, rows)
    return x + width * y


def projection_profile(histogram: Histogram, axes: str, name: str | None) -> Any:
    """``TH3::Project3DProfile``: a ``TProfile2D`` of the third axis' mean in bins of two.

    Each bin holds the mean of the axis summed over, weighted by the contents of the bins it
    sums; the axes kept keep their labels and ranges, as ``DoProjection`` keeps them. ROOT names
    the profile ``<histogram>_p<axes>`` and titles it ``<title> profile <axes> projection`` -
    measured on the 6.40 oracle, which prints ``cube_pyx`` and ``a cube profile yx projection`` for
    a cube called ``cube`` - and the letters are read the way ``DoProjection`` reads them.
    """
    from .profile import Profile

    kept = _letters(histogram, axes)
    if len(kept) != 2:
        raise ValueError(
            f"a 3-D histogram is profiled along two of its axes, and {axes!r} names "
            f"{len(kept)}: give two letters of 'xyz'"
        )
    kept.reverse()  # ROOT reads a projection's letters the other way round: first along y
    third = next(axis for axis in range(3) if axis not in kept)
    cells = histogram.values(flow=True)[1:-1, 1:-1, 1:-1]
    grid = np.moveaxis(cells, third, -1) if third != 2 else cells
    over = histogram.axes[third].root_centers()[1:-1]
    weights = grid.sum(axis=-1)
    sums = (grid * over).sum(axis=-1)
    means = np.divide(sums, weights, out=np.zeros_like(sums), where=weights != 0)
    made = Profile.book(
        name or f"{histogram.name}_p{axes}",
        *[_spec(histogram.axes[axis]) for axis in kept],
        title=f"{histogram.title} profile {axes} projection",
        labels=[histogram.axes[axis].title for axis in kept],
    )
    xs = np.repeat(histogram.axes[kept[0]].root_centers()[1:-1], made.axes[1].nbins)
    ys = np.tile(histogram.axes[kept[1]].root_centers()[1:-1], made.axes[0].nbins)
    made.fill(xs, ys, means.ravel(order="C"), weight=weights.ravel(order="C"))
    _keep_labels(made, histogram, kept)
    return made
