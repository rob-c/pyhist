"""Arithmetic: ROOT's ``Add``, ``Scale``, ``Multiply``, ``Divide`` and ``Merge``.

Adding two histograms is not adding two arrays. The errors propagate - in
quadrature for a sum, by the relative errors for a product or a ratio, and by
the binomial formula for an efficiency - the running sums behind the mean and
the spread are carried along where they still mean something and rebuilt from
the bins where they do not, and the number of entries follows rules of its
own. Every function here does what the ROOT method it is named after does, in
the same order, so the numbers that come out are ROOT's.

A profile's bins are means rather than counts, and ROOT's arithmetic on them
is a different arithmetic; only merging and adding - adding up what went into
each bin, as ``hadd`` does, which ``Profile.merge`` and ``Profile.add`` do - are
offered for profiles, and the rest refuses them.
"""

from __future__ import annotations

import copy as _copy
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from pymaths.contraction import fmuladd

from . import errors as _errors
from .filling import add_to_cells, flow_counted, running, store_cells
from .moments import integral, statistics

if TYPE_CHECKING:  # pragma: no cover - for the type checker, not for running
    from .hist import Histogram

    H = TypeVar("H", bound=Histogram)

__all__ = [
    "add",
    "combine",
    "compatible",
    "copied",
    "divide",
    "merge",
    "multiply",
    "normalized",
    "product_of",
    "put_statistics",
    "quotient_of",
    "reset",
    "reset_statistics",
    "scale",
]

#: What ROOT keeps in ``fMaximum`` and ``fMinimum`` for a limit never set;
#: every operation that changes the bins forgets any that was.
UNSET = -1111.0


def _describe(histogram: Histogram) -> str:
    return " by ".join(
        f"{axis.nbins} bins from {axis.low:g} to {axis.high:g}" for axis in histogram.axes
    )


def compatible(one: Histogram, other: Histogram) -> None:
    """Refuse two histograms whose bins are not the same bins, naming both."""
    if one.axes != other.axes:
        raise ValueError(
            f"{one.name!r} and {other.name!r} are binned differently - {_describe(one)} "
            f"against {_describe(other)} - and ROOT's arithmetic goes bin by bin, so it "
            f"needs the same bins in both"
        )


def _counting(*histograms: Histogram) -> None:
    for histogram in histograms:
        if histogram.kind == "MEAN":
            raise _errors.unsupported_error(
                f"{histogram.name!r} is a profile, whose bins are means rather than counts, "
                f"and this arithmetic is a histogram's; Profile.merge adds profiles up the "
                f"way hadd does"
            )


def copied(histogram: H, name: str | None = None) -> H:
    """``Clone``: the same histogram, members and all, sharing nothing with this one."""
    made = type(histogram)(histogram.classname, _copy.deepcopy(histogram.members))
    if name is not None:
        made._core["TNamed"]["fName"] = str(name)
    return made


def put_statistics(histogram: Histogram, found: list[float]) -> None:
    """``PutStats``: set the running sums, each where the class keeps it."""
    homes = histogram._moment_homes()
    for name, value in zip(histogram._moment_names(), found, strict=False):
        homes[name][name] = float(value)


def reset_statistics(histogram: Histogram) -> None:
    """``ResetStats``: throw the running sums away and make them again from the bins.

    The entries go the same way, but over every bin, the flow ones too, as
    ROOT 6.40 counts them: the total weight, sign and all, or - when the
    histogram keeps the squares of its weights - the effective number of
    entries, the total squared over the sum of the squared errors. ROOT's
    own runs say so: ten fills of which two fell in the flow reset to ten
    entries, not eight, and a bin set to ``-3`` in an otherwise single-fill
    histogram resets it to ``-2``. A histogram whose moments count what fell off
    its axes has them all in its total weight already, and that is its entries.
    """
    core = histogram._core
    histogram._moment_homes()["fTsumw"]["fTsumw"] = 0.0
    core["fEntries"] = 1.0
    put_statistics(histogram, statistics(histogram))
    if flow_counted(histogram) and histogram.axes[0].range is None:
        core["fEntries"] = abs(histogram._moment_homes()["fTsumw"]["fTsumw"])
    else:
        core["fEntries"] = _entries_of_every_bin(histogram)


def _entries_of_every_bin(histogram: Histogram) -> float:
    """The entries ``ResetStats`` works out: every bin's weight, or their effective number."""
    summed = running(0.0, histogram.values(flow=True).ravel(order="F"))
    if not len(histogram._core["fSumw2"]):
        return summed
    spread = running(0.0, histogram.variances(flow=True).ravel(order="F"))
    return summed * summed / spread if spread > 0 else summed


def _forget_limits(histogram: Histogram) -> None:
    histogram._core["fMaximum"] = histogram._core["fMinimum"] = UNSET


def _sum_of_weights(histogram: Histogram) -> float:
    return float(histogram.values().astype(np.float64).sum())


def add(histogram: Histogram, other: Histogram, factor: float) -> None:
    """``TH1::Add(other, factor)``: this plus ``factor`` times ``other``, in place.

    The errors add in quadrature, and any factor but one starts them being kept. With a factor
    of zero or more the running sums add too, weighted as the bins are; a negative factor - a
    subtraction - could leave them describing a negative variance, and ROOT rebuilds them
    from the bins instead, as this does.

    ``other`` is taken at its normalisation, if it was given one with ``SetNormFactor``, as
    ROOT takes it.
    """
    _counting(histogram, other)
    compatible(histogram, other)
    _keep_squares(histogram, factor != 1.0, other)
    entries = histogram.entries + other.entries
    mine, theirs = statistics(histogram), statistics(other)
    _forget_limits(histogram)
    norm = float(other._core["fNormFactor"])
    scaled = norm / _sum_of_weights(other) if norm != 0 else 1.0
    spread = other._variance_cells()
    add_to_cells(histogram._cells(), factor * scaled * other._bins.astype(np.float64))
    squares = histogram._sumw2()
    if squares is not None:
        squares[:] = fmuladd(factor * factor * (scaled * scaled), spread, squares)
    if factor < 0:
        reset_statistics(histogram)
        return
    found = [
        fmuladd(factor * factor if at == 1 else factor, b, a)
        for at, (a, b) in enumerate(zip(mine, theirs, strict=False))
    ]
    put_statistics(histogram, found)
    _count_entries(histogram, entries, factor == 1.0)


def combine(histogram: Histogram, one: Histogram, other: Histogram, c1: float, c2: float) -> None:
    """``TH1::Add(one, other, c1, c2)``: this becomes ``c1`` of one plus ``c2`` of the other.

    Either of them may be this one. The running sums add unless one is taken from the other.
    """
    _counting(histogram, one, other)
    compatible(histogram, one)
    compatible(one, other)
    _keep_squares(histogram, (c1, c2) != (1.0, 1.0), one, other)
    entries = abs(fmuladd(c1, one.entries, c2 * other.entries))
    mine, theirs = statistics(one), statistics(other)
    first, second = one._variance_cells(), other._variance_cells()
    _forget_limits(histogram)
    values = fmuladd(c1, one._bins.astype(np.float64), c2 * other._bins.astype(np.float64))
    store_cells(histogram._cells(), values)
    squares = histogram._sumw2()
    if squares is not None:
        squares[:] = fmuladd(c1 * c1, first, c2 * c2 * second)
    if c1 * c2 < 0:
        reset_statistics(histogram)
        return
    found = [
        fmuladd(c1 * c1, a, c2 * c2 * b) if at == 1 else fmuladd(c1, a, c2 * b)
        for at, (a, b) in enumerate(zip(mine, theirs, strict=False))
    ]
    put_statistics(histogram, found)
    _count_entries(histogram, entries, (c1, c2) == (1.0, 1.0))


def _keep_squares(histogram: Histogram, always: bool, *others: Histogram) -> None:
    """``Sumw2`` where the errors can no longer be read off the bins: whatever is done to them
    asks for it ``always``, or one of those it is done with keeps its own."""
    if histogram._sumw2() is None and (always or any(h._sumw2() is not None for h in others)):
        histogram._ensure_sumw2()


def _count_entries(histogram: Histogram, entries: float, simple: bool) -> None:
    """The entries after an addition: both histograms' added up for a ``simple`` one, and
    otherwise how many unweighted ones the errors are worth - left alone where they are nil."""
    if simple:
        histogram._core["fEntries"] = entries
        return
    squares = histogram._sumw2()
    if squares is not None and running(0.0, squares) > 0:
        histogram._core["fEntries"] = _entries_of_every_bin(histogram)


def scale(histogram: Histogram, factor: float, width: bool) -> None:
    """``TH1::Scale(factor)``, in place; ``width`` divides each bin by its size as well.

    A histogram scaled by anything but one starts keeping the squares of its
    weights first, because its errors are no longer the roots of its counts.
    Scaling by bin size is ``Scale(factor, "width")``, after which ROOT - and
    this - make the running sums and the entries again from the bins.
    """
    _counting(histogram)
    if histogram._sumw2() is None and factor != 1.0:
        histogram._ensure_sumw2()
    if width:
        _scale_by_size(histogram, factor)
        return
    cells = histogram._cells()
    store_cells(cells, factor * cells.astype(np.float64))
    squares = histogram._sumw2()
    if squares is not None:
        squares *= factor * factor
    found = statistics(histogram)
    put_statistics(
        histogram, [(factor * factor if at == 1 else factor) * v for at, v in enumerate(found)]
    )
    _forget_limits(histogram)


def _volumes(histogram: Histogram) -> np.ndarray[Any, Any]:
    """The size of every cell, flow and all, in the order the bins are kept."""
    size = np.ones(())
    for axis in histogram.axes:
        size = np.multiply.outer(size, axis.root_widths())
    return size.ravel(order="F")


def _scale_by_size(histogram: Histogram, factor: float) -> None:
    size = _volumes(histogram)
    squares = histogram._sumw2()
    cells = histogram._cells()
    store_cells(cells, factor * cells.astype(np.float64) / size)
    if squares is not None:
        error = np.sqrt(squares) / size
        squares[:] = factor * factor * error * error
    reset_statistics(histogram)
    _forget_limits(histogram)


def multiply(histogram: Histogram, other: Histogram) -> None:
    """``TH1::Multiply(other)``: this times ``other`` bin by bin, in place.

    The relative errors add in quadrature; the running sums are made again
    from the bins, since a product of histograms has no fills behind it.
    """
    product_of(histogram, histogram, other, 1.0, 1.0)


def product_of(
    histogram: Histogram, one: Histogram, other: Histogram, c1: float, c2: float
) -> None:
    """``TH1::Multiply(one, other, c1, c2)``: this becomes ``(c1 * one) * (c2 * other)``."""
    _counting(histogram, one, other)
    compatible(histogram, one)
    compatible(one, other)
    _keep_squares(histogram, False, one, other)
    mine, theirs = one._bins.astype(np.float64), other._bins.astype(np.float64)
    first, second = one._variance_cells(), other._variance_cells()
    squares = histogram._sumw2()
    if squares is not None:
        summed = fmuladd(first * theirs, theirs, second * mine * mine)
        squares[:] = c1 * c1 * (c2 * c2) * summed
    store_cells(histogram._cells(), c1 * mine * c2 * theirs)
    _forget_limits(histogram)
    reset_statistics(histogram)


def divide(histogram: Histogram, other: Histogram, binomial: bool) -> None:
    """``TH1::Divide``: this over ``other`` bin by bin, in place; zero where ``other`` is.

    Without ``binomial`` the errors are those of a ratio of independent
    numbers. With it they are ROOT's option ``"B"``: this is taken to be a
    subset of ``other`` - what passed, out of what was tried - and the error
    is the binomial one, zero where every one passed; the entries become
    ``other``'s, as ROOT has them.
    """
    _become_ratio(histogram, histogram, other, _binomial if binomial else _ratio)
    if binomial:
        histogram._core["fEntries"] = other.entries


def quotient_of(
    histogram: Histogram, one: Histogram, other: Histogram, c1: float, c2: float, binomial: bool
) -> None:
    """``TH1::Divide(one, other, c1, c2, option)``: this becomes ``c1 * one / (c2 * other)``.

    The factors scale the ratio alone with ``binomial``: its error is of the counts.
    """
    entries = other.entries

    def spread(top: Any, bottom: Any, above: Any, below: Any) -> Any:
        tops, bottoms, c1sq, c2sq = top * top, bottom * bottom, c1 * c1, c2 * c2
        summed = fmuladd(above, bottoms, below * tops)
        return c1sq * c2sq * summed / (c2sq * c2sq * bottoms * bottoms)

    _become_ratio(histogram, one, other, _binomial if binomial else spread, c1, c2)
    if binomial:
        histogram._core["fEntries"] = entries


def _become_ratio(
    histogram: Histogram,
    one: Histogram,
    other: Histogram,
    spread: Callable[..., Any],
    c1: float = 1.0,
    c2: float = 1.0,
) -> None:
    """The bins of a ratio, and its squared errors as ``spread`` works them out from both
    contents and both squared errors."""
    _counting(histogram, one, other)
    compatible(histogram, one)
    compatible(one, other)
    _keep_squares(histogram, spread is _binomial, one, other)
    top, bottom = one._bins.astype(np.float64), other._bins.astype(np.float64)
    above, below = one._variance_cells(), other._variance_cells()
    squares = histogram._sumw2()
    with np.errstate(all="ignore"):
        store_cells(histogram._cells(), np.where(bottom != 0, c1 * top / (c2 * bottom), 0.0))
        if squares is not None:
            squares[:] = np.where(bottom != 0, spread(top, bottom, above, below), 0.0)
    _forget_limits(histogram)
    reset_statistics(histogram)


def _ratio(top: Any, bottom: Any, above: Any, below: Any) -> Any:
    square = bottom * bottom
    return fmuladd(above, square, below * top * top) / (square * square)


def _binomial(top: Any, bottom: Any, above: Any, below: Any) -> Any:
    tops, bottoms = top * top, bottom * bottom
    weight = 1.0 - 2.0 * top / bottom
    found = np.abs(fmuladd(weight, above, tops * below / bottoms) / bottoms)
    return np.where(top != bottom, found, 0.0)


def reset(histogram: Histogram) -> None:
    """``TH1::Reset``: every bin, square and running sum back to zero, and no entries."""
    store_cells(histogram._cells(), np.zeros(len(histogram._bins)))
    for held in histogram._per_cell():
        held[:] = 0.0
    put_statistics(histogram, [0.0] * len(histogram._moment_names()))
    histogram._core["fEntries"] = 0.0


def normalized(histogram: H, width: bool) -> H:
    """A copy scaled so that its bins add to one - or, with ``width``, its density.

    With ``width`` each bin is also divided by its size, so the bins times
    their sizes add to one: ``h->Scale(1/h->Integral(), "width")``.
    """
    total = integral(histogram, None, None, False)[0]
    if total == 0:
        raise ValueError(
            f"{histogram.name!r} has nothing on its axes to normalise: its bins add to zero"
        )
    made = copied(histogram)
    scale(made, 1.0 / total, width)
    return made


def merge(histograms: Iterable[H]) -> H:
    """``TH1::Merge``: one histogram holding everything the others hold, as ``hadd`` makes.

    The bins, the squares of the weights, the running sums and the entries
    all add up, and so, for profiles, do the sums of weights per bin. All of
    them must be binned alike, and all histograms or all profiles.
    """
    given = list(histograms)
    if not given:
        raise ValueError("merging needs at least one histogram to start from")
    first = given[0]
    for other in given[1:]:
        if other.kind != first.kind:
            raise TypeError(
                f"{first.name!r} and {other.name!r} are a histogram and a profile, and a "
                f"merge adds up one kind of thing"
            )
        compatible(first, other)
    made = copied(first)
    totals, entries = statistics(first), first.entries
    for other in given[1:]:
        totals = [a + b for a, b in zip(totals, statistics(other), strict=False)]
        entries += other.entries
        made._merge_cells(other)
    put_statistics(made, totals)
    made._core["fEntries"] = entries
    return made
