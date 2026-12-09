"""Histograms of any number of axes: what ``THnSparse`` and ``THn`` share, and ``THn`` itself.

ROOT's ``THnBase`` is a list of axes, the running sums every fill adds to, and bins numbered
one after another - in the order they were first filled for a sparse histogram, which keeps
only those, and in the order of a grid for a dense one, which keeps them all. A bin is found
from a value along each axis the way ``TAxis::FindBin`` finds it, and from there everything -
the content, the squared weights, the coordinates back - is a question about that number.

What both kinds answer the same way lives here: finding a bin, the running sums of a fill, the
filled bins as arrays, and projecting them onto a few of the axes - a grid the ``pyroot``
layer turns into the ``TH1D``, ``TH2D`` or ``TH3D`` ROOT returns, summed in the order ROOT
sums them so the doubles agree. :class:`DenseHistogram` is ``THnT<T>``'s storage; the sparse
one is :class:`~.sparse.SparseHistogram`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
from pycppstd.contraction import fmuladd

from .fillrandom import AXIS_RANGE

__all__ = [
    "DENSE",
    "DTYPES",
    "DenseHistogram",
    "NDHistogram",
    "Part",
    "Projected",
    "booked_axis",
    "find_bin",
]

#: The numbers each of ROOT's arrays keeps, as NumPy spells them.
DTYPES: dict[str, Any] = {
    "TArrayD": np.float64,
    "TArrayF": np.float32,
    "TArrayL64": np.int64,
    "TArrayI": np.int32,
    "TArrayS": np.int16,
    "TArrayC": np.int8,
}

#: ``THnT<T>``'s element type for each array class, as the class name spells it.
_ELEMENTS = {
    "TArrayD": "double",
    "TArrayF": "float",
    "TArrayL64": "Long64_t",
    "TArrayI": "int",
    "TArrayS": "short",
    "TArrayC": "char",
}

#: The dense classes, as a key names them, and the array class each keeps its numbers as.
DENSE = {f"THnT<{element}>": held for held, element in _ELEMENTS.items()}

#: The ``TAttAxis`` of a ``TAxis`` made on its own, as ``THnBase`` makes its axes: what
#: ROOT 6.40.04 writes of one, read from ``tests/data/sparse-6.40.root``.
LONE_AXIS: dict[str, Any] = {
    "fNdivisions": 0,
    "fAxisColor": 0,
    "fLabelColor": 0,
    "fLabelFont": 0,
    "fLabelOffset": 0.0,
    "fLabelSize": 0.0,
    "fTickLength": 0.0,
    "fTitleOffset": 0.0,
    "fTitleSize": 0.05,
    "fTitleColor": 1,
    "fTitleFont": 42,
}


class Part:
    """An object written inside another one: its class, and the members it is written from.

    The writer lays out anything that names a class it has a layout for and hands over its
    members, so the axes, chunks and arrays of a histogram of many axes are handed over as
    these rather than as objects of the ``io`` layer, which this one may not import.
    """

    __slots__ = ("classname", "members")

    def __init__(self, classname: str, members: Any) -> None:
        #: The class it is written as.
        self.classname = classname
        #: What it is written from: a dict of members, or an array's values.
        self.members = members

    def __repr__(self) -> str:
        return f"<Part {self.classname}>"


def booked_axis(
    index: int, nbins: int, low: float, high: float, edges: Any = None
) -> dict[str, Any]:  # fmt: skip
    """The members of axis ``index`` of a ``THnBase``: ``axis0`` and on, untitled.

    ``edges``, when given, are every edge of an unevenly binned axis, and say its count and
    its ends themselves.
    """
    stored = np.asarray(edges if edges is not None else (), dtype=np.float64)
    if len(stored):
        nbins, low, high = len(stored) - 1, float(stored[0]), float(stored[-1])
    return {
        "TNamed": {"fName": f"axis{index}", "fTitle": ""},
        "TAttAxis": dict(LONE_AXIS),
        "fNbins": int(nbins),
        "fXmin": float(low),
        "fXmax": float(high),
        "fXbins": stored,
        "fFirst": 0,
        "fLast": 0,
        "fBits2": 0,
        "fTimeDisplay": False,
        "fTimeFormat": "",
        "fLabels": None,
        "fModLabs": None,
    }


def find_bin(row: dict[str, Any], x: float) -> int:
    """``TAxis::FindBin`` of one value, as ROOT 6.40 finds it: 0 below, ``nbins + 1`` at or
    above the top - and for a NaN - and in between the bin whose edges hold it.

    An evenly binned axis divides by the width and then moves one bin either way if the
    division rounded across an edge, so the bin found is the one its own edges say.
    """
    low, high, nbins = row["fXmin"], row["fXmax"], row["fNbins"]
    if x < low:
        return 0
    if not x < high:
        return int(nbins) + 1
    edges = row["fXbins"]
    if len(edges):
        return int(np.searchsorted(edges, x, side="right"))
    width = (high - low) / nbins
    near = int((x - low) / width)
    return 1 + near - int(x < low + width * near) + int(low + width * (near + 1) <= x)


def low_edge(row: dict[str, Any], bin: int) -> float:
    """``TAxis::GetBinLowEdge``: the edge a bin starts at, flow bins on the even formula."""
    edges, nbins = row["fXbins"], int(row["fNbins"])
    if len(edges) and 1 <= bin <= nbins + 1:
        return float(edges[bin - 1])
    return float(row["fXmin"] + (bin - 1) * ((row["fXmax"] - row["fXmin"]) / nbins))


def up_edge(row: dict[str, Any], bin: int) -> float:
    """``TAxis::GetBinUpEdge``: the edge a bin ends at."""
    edges, nbins = row["fXbins"], int(row["fNbins"])
    if len(edges) and 1 <= bin <= nbins:
        return float(edges[bin])
    return float(row["fXmin"] + bin * ((row["fXmax"] - row["fXmin"]) / nbins))


def ranged(row: dict[str, Any]) -> bool:
    """Has the axis a range set on it - ``TAxis::kAxisRange``?"""
    return bool(int(row["TNamed"].get("fBits", 0) or 0) & AXIS_RANGE)


def first_last(row: dict[str, Any]) -> tuple[int, int]:
    """``GetFirst`` and ``GetLast``: the range set, or every bin but the two at the ends."""
    if ranged(row):
        return int(row["fFirst"]), int(row["fLast"])
    return 1, int(row["fNbins"])


def caster(held: str) -> Callable[[float], float]:
    """How a value is stored in an array of class ``held``: ``TArray::SetAt``'s cast.

    A float is rounded to single precision; a whole number is cut towards zero and wraps
    round its width, as C++'s conversion does on the machines ROOT runs on.
    """
    dtype = np.dtype(DTYPES[held])
    if dtype.kind == "f":
        return float if dtype.itemsize == 8 else _single
    span = 1 << (8 * dtype.itemsize)

    def whole(value: float) -> float:
        return float((int(value) + span // 2) % span - span // 2)

    return whole


def _single(value: float) -> float:
    return float(np.float32(value))


class Projected(NamedTuple):
    """A projection onto a few axes, as the histogram ROOT returns it is to be filled.

    ``axes`` is each target axis as ``(nbins, low, high, edges, title)``, ``edges`` empty
    for an even one; ``values`` and ``squares`` are the cells in ROOT's global bin order,
    the flow bins included - ``squares`` ``None`` when no errors were asked for or kept;
    ``skipped`` says whether a range left some filled bin out, which is when ROOT works the
    entries out again from the bins.
    """

    axes: list[tuple[int, float, float, np.ndarray[Any, Any], str]]
    values: np.ndarray[Any, Any]
    squares: np.ndarray[Any, Any] | None
    skipped: bool


class NDHistogram:
    """What ``THnSparse`` and ``THn`` share: axes, running sums, and bins found by number.

    A subclass keeps the bins: :meth:`bin` finds or makes one from its coordinates,
    :meth:`content` and :meth:`set_content` read and write it, and :meth:`filled` hands
    every bin there is back as arrays, in the order the bins are numbered.
    """

    #: The array class the contents are kept in, which says what they are rounded to.
    held = "TArrayD"

    def __init__(self, classname: str, named: dict[str, Any], rows: list[dict[str, Any]]):
        #: The class it is written as, such as ``THnSparseT<TArrayD>``.
        self.classname = classname
        #: ``TNamed``'s members: name, title and the bits.
        self.named = named
        #: Each axis as the members of its ``TAxis``, which is where a range set on one goes.
        self.rows = rows
        dim = len(rows)
        #: ``fEntries``: how many times it was filled.
        self.entries = 0.0
        #: ``fTsumw`` and ``fTsumw2`` - the latter ``-1`` until errors are kept.
        self.tsumw, self.tsumw2 = 0.0, -1.0
        #: ``fTsumwx`` and ``fTsumwx2``, one of each per axis.
        self.tsumwx, self.tsumwx2 = [0.0] * dim, [0.0] * dim

    # -- the sums -----------------------------------------------------------------------

    def _read_sums(self, base: dict[str, Any]) -> None:
        """The running sums a file kept, in ``THnBase``'s members."""
        self.entries = float(base.get("fEntries") or 0.0)
        self.tsumw = float(base.get("fTsumw") or 0.0)
        self.tsumw2 = float(base.get("fTsumw2", -1.0))
        dim = len(self.rows)
        self.tsumwx = _floats(base.get("fTsumwx"), dim)
        self.tsumwx2 = _floats(base.get("fTsumwx2"), dim)

    @property
    def errors(self) -> bool:
        """``GetCalculateErrors``: are the squared weights kept?"""
        return self.tsumw2 >= 0.0

    @property
    def name(self) -> str:
        return str(self.named.get("fName", ""))

    @property
    def title(self) -> str:
        return str(self.named.get("fTitle", ""))

    @property
    def dimensions(self) -> int:
        return len(self.rows)

    @property
    def shape(self) -> tuple[int, ...]:
        """How many bins along each axis, not counting the two at the ends."""
        return tuple(int(row["fNbins"]) for row in self.rows)

    # -- filling ------------------------------------------------------------------------

    def locate(self, x: Sequence[float]) -> tuple[int, ...]:
        """The bin each value falls in along its axis, flow bins counted."""
        return tuple(find_bin(row, float(value)) for row, value in zip(self.rows, x, strict=False))

    def fill(self, x: Sequence[float], weight: float = 1.0) -> int:
        """``Fill(x, w)``: the bin ``x`` is in, made if it is new, given ``w``.

        The sums along each axis are ``UpdateXStat``'s, each a multiply and an add that
        ROOT's compiler fuses into one rounding where the machine can, so they are fused here
        where it does.
        """
        if self.errors:
            for d, value in enumerate(x[: self.dimensions]):
                self.tsumwx[d] = fmuladd(weight, value, self.tsumwx[d])
                self.tsumwx2[d] = fmuladd(weight * value, value, self.tsumwx2[d])
        bin = self.bin(self.locate(x), allocate=True)
        self.fill_bin(bin, weight)
        return bin

    def count_fill(self, weight: float) -> None:
        """``FillBinBase``: one more entry, and the sums of the weights if errors are kept."""
        self.entries += 1.0
        if self.errors:
            self.tsumw += weight
            self.tsumw2 = fmuladd(weight, weight, self.tsumw2)

    def reset_sums(self) -> None:
        """``ResetBase``: no entries and no sums, and errors no longer kept."""
        self.entries, self.tsumw, self.tsumw2 = 0.0, 0.0, -1.0

    # -- what a subclass keeps ------------------------------------------------------------

    @classmethod
    def booked(cls, held: str, named: dict[str, Any], rows: list[dict[str, Any]]) -> Any:
        """A new, empty one of array class ``held`` over these axes."""
        raise NotImplementedError

    def bin(self, coordinates: Sequence[int], allocate: bool = False) -> int:
        """The number of the bin at these coordinates, or ``-1``."""
        raise NotImplementedError

    def fill_bin(self, bin: int, weight: float) -> None:
        """``FillBin``: ``weight`` added to a bin, and counted."""
        raise NotImplementedError

    def filled(
        self,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
        """Every bin there is: coordinates, contents and squared weights, by bin number."""
        raise NotImplementedError

    def count(self) -> int:
        """``GetNbins``: how many bins there are to iterate over."""
        raise NotImplementedError

    # -- the bins in range ----------------------------------------------------------------

    def in_range(self, coordinates: np.ndarray[Any, Any], ignored: Iterable[int] = ()) -> Any:
        """Which rows of coordinates every ranged axis but the ``ignored`` ones lets in."""
        inside = np.ones(len(coordinates), dtype=bool)
        left_out = set(ignored)
        for d, row in enumerate(self.rows):
            if d in left_out or not ranged(row):
                continue
            first, last = first_last(row)
            inside &= (coordinates[:, d] >= first) & (coordinates[:, d] <= last)
        return inside

    def integral(self, respect_range: bool) -> float:
        """``Integral``: every bin's content added up, in bin order."""
        coordinates, values, _ = self.filled()
        if respect_range:
            values = values[self.in_range(coordinates)]
        return float(np.cumsum(values)[-1]) if len(values) else 0.0  # one after another

    # -- projecting -----------------------------------------------------------------------

    def target_axes(
        self, dims: Sequence[int], keep: bool
    ) -> tuple[list[tuple[int, float, float, np.ndarray[Any, Any], str]], list[int]]:
        """Each target axis as ``CreateHist`` sets it, and the bin offset of each.

        A ranged source axis gives an axis of only the bins in its range - unless ``keep``
        says to keep the whole one, as ``"A"`` and ``"O"`` do.
        """
        made, offsets = [], []
        for d in dims:
            row = self.rows[d]
            title = str(row["TNamed"].get("fTitle", ""))
            if ranged(row) and not keep:
                axis, offset = _cut_axis(row)
            else:
                axis = (int(row["fNbins"]), float(row["fXmin"]), float(row["fXmax"]),
                        np.asarray(row["fXbins"], dtype=np.float64))  # fmt: skip
                offset = 0
            made.append((*axis, title))
            offsets.append(offset)
        return made, offsets

    def project(
        self, dims: Sequence[int], *, errors: bool = False, keep: bool = False,
        ignore: bool = False,
    ) -> Projected:  # fmt: skip
        """``ProjectionAny`` for a ``TH1D``, ``TH2D`` or ``TH3D``: the bins in range summed
        onto the axes ``dims``, in bin order, as ROOT adds them.

        ``errors`` is option ``"E"``, ``keep`` ``"O"`` and ``ignore`` ``"A"`` - which also
        keeps the target axes whole.
        """
        axes, offsets = self.target_axes(dims, keep or ignore)
        coordinates, values, squares = self.filled()
        inside = self.in_range(coordinates, dims if ignore else ())
        skipped = not bool(inside.all())
        coordinates, values = coordinates[inside], values[inside]
        cells = _global(coordinates[:, list(dims)] - np.asarray(offsets), axes)
        grid = np.zeros(math.prod(axis[0] + 2 for axis in axes), dtype=np.float64)
        np.add.at(grid, cells, values)
        found = None
        if errors or self.errors:
            weights = values if squares is None else squares[inside]
            found = _summed_errors(len(grid), cells, weights)
        return Projected(axes, grid, found, skipped)

    def project_nd(
        self, dims: Sequence[int], *, errors: bool = False, keep: bool = False,
        ignore: bool = False,
    ) -> NDHistogram:  # fmt: skip
        """``ProjectionAny`` for a histogram of this kind: the bins in range added, one at a
        time in bin order, into a new one over the axes ``dims`` - a copy of each, cut to
        its range unless ``keep`` or ``ignore`` say otherwise."""
        name, title = self.projection_name(dims)
        rows = [_target_row(self.rows[d], keep or ignore) for d in dims]
        made: NDHistogram = type(self).booked(self.held, {"fName": name, "fTitle": title}, rows)
        offsets = self.target_axes(dims, keep or ignore)[1]
        coordinates, values, squares = self.filled()
        inside = self.in_range(coordinates, dims if ignore else ())
        weights = values if squares is None else squares
        moved = (coordinates[inside][:, list(dims)] - np.asarray(offsets, dtype=np.int64))
        _added(made, moved, values[inside], weights[inside] if errors or self.errors else None)
        made.entries = self.entries
        return made

    def add_error2(self, bin: int, value: float) -> None:
        """``AddBinError2``: ``value`` added to a bin's squared weights."""
        raise NotImplementedError

    def add_content(self, bin: int, value: float) -> None:
        """``AddBinContent``: ``value`` added to a bin's content, nothing counted."""
        raise NotImplementedError

    def projection_name(self, dims: Sequence[int]) -> tuple[str, str]:
        """The name and title ``ProjectionAny`` gives what it makes."""
        name = self.name + "_proj" + "".join(f"_{d}" for d in dims)
        title = self.title
        at = title.find(";")
        if at < 0:
            return name, title + " projection " + "".join(self._axis_title(d) for d in dims)
        inserted = ""
        for d in range(len(dims) - 1, -1, -1):  # ROOT inserts the first axes' titles here
            inserted = self._axis_title(d) + inserted
            if d:
                inserted = ", " + inserted
        return name, title[:at] + " projection " + inserted + title[at:]

    def _axis_title(self, d: int) -> str:
        return str(self.rows[d]["TNamed"].get("fTitle", ""))

    # -- written ----------------------------------------------------------------------------

    def base_members(self) -> dict[str, Any]:
        """``THnBase``'s members, as they are written."""
        return {
            "TNamed": self.named,
            "fNdimensions": self.dimensions,
            "fAxes": [Part("TAxis", row) for row in self.rows],
            "fEntries": self.entries,
            "fTsumw": self.tsumw,
            "fTsumw2": self.tsumw2,
            "fTsumwx": np.asarray(self.tsumwx, dtype=np.float64),
            "fTsumwx2": np.asarray(self.tsumwx2, dtype=np.float64),
        }


def plain(parts: Any) -> list[Any]:
    """Members as a file gives them, from members as this writes them: a part written inside
    another is its members."""
    return [getattr(part, "members", part) for part in parts]


def _floats(values: Any, dim: int) -> list[float]:
    """An array of sums read, as one float per axis - zeros where the file kept none."""
    found = [float(value) for value in (values if values is not None else ())]
    return (found + [0.0] * dim)[:dim]


def _cut_axis(row: dict[str, Any]) -> tuple[tuple[int, float, float, np.ndarray[Any, Any]], int]:
    """The axis ``CreateHist`` makes of a ranged one: only its bins in range, flow excluded."""
    first, last = first_last(row)
    lowest, highest = max(first, 1), min(last, int(row["fNbins"]))
    nbins = highest - lowest + 1
    edges = np.asarray(row["fXbins"], dtype=np.float64)
    if len(edges):
        kept = edges[lowest - 1 : lowest + nbins].copy()
        axis = (nbins, float(kept[0]), float(kept[-1]), kept)
    else:
        axis = (nbins, low_edge(row, lowest), up_edge(row, highest), np.zeros(0))
    return axis, max(first - 1, 0)


def _added(
    made: NDHistogram, where: np.ndarray[Any, Any], values: np.ndarray[Any, Any],
    errors: np.ndarray[Any, Any] | None,
) -> None:  # fmt: skip
    """Each bin added into ``made`` at its coordinates, one after another - its squared
    weights first, when there are, and then its content, as ``ProjectionAny`` adds them."""
    for at, coordinates in enumerate(where.tolist()):
        bin = made.bin(coordinates, allocate=True)
        if errors is not None:
            made.add_error2(bin, float(errors[at]))
        made.add_content(bin, float(values[at]))


def _target_row(row: dict[str, Any], keep: bool) -> dict[str, Any]:
    """The copy of an axis ``THnBase::Init`` makes for a projection: cut to its range and
    the range let go - or, kept whole, every bin shown again."""
    made = copy.deepcopy(row)
    if keep:  # SetRange(0, 0)
        made["fFirst"], made["fLast"] = 1, int(made["fNbins"])
    elif ranged(row):  # TAxis::Set, which leaves fFirst and fLast as they were
        (nbins, low, high, edges), _ = _cut_axis(row)
        made.update(fNbins=nbins, fXmin=low, fXmax=high, fXbins=edges)
    named = made["TNamed"]
    named["fBits"] = int(named.get("fBits", 0) or 0) & ~AXIS_RANGE
    return made


def _global(coordinates: np.ndarray[Any, Any], axes: list[Any]) -> np.ndarray[Any, Any]:
    """Each row of coordinates as ROOT's global bin: ``x + (nx + 2) * (y + (ny + 2) * z)``."""
    cells = np.zeros(len(coordinates), dtype=np.int64)
    stride = 1
    for d, axis in enumerate(axes):
        cells += coordinates[:, d] * stride
        stride *= axis[0] + 2
    return cells


def _summed_errors(
    size: int, cells: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """The squared errors ``ProjectionAny`` leaves: each bin's added to its target's as
    ``SetBinError(sqrt(old + new))`` does, so the root and the square round as ROOT's do."""
    found = [0.0] * size
    for cell, weight in zip(cells.tolist(), weights.tolist(), strict=True):
        found[cell] = math.sqrt(found[cell] + weight) ** 2
    return np.asarray(found, dtype=np.float64)


class DenseHistogram(NDHistogram):
    """``THnT<T>``: every bin of the grid kept, flow bins included, numbered as the grid is
    laid out - the last axis fastest.

    The contents are made only when something is first written to them, as
    ``TNDArrayT``'s are, so an empty one is written with no contents at all.
    """

    def __init__(self, classname: str, members: dict[str, Any]) -> None:
        dense = members["THn"]
        base = dense["THnBase"]
        super().__init__(classname, base["TNamed"], plain(base["fAxes"]))
        self._read_sums(base)
        #: The array class of the contents, from the class name.
        self.held = DENSE[classname]
        #: Each axis's cells, the two flow bins included.
        self.cells = tuple(int(row["fNbins"]) + 2 for row in self.rows)
        #: The contents, or ``None`` until first written.
        self.data = _grid(members.get("fArray"), self.cells, DTYPES[self.held])
        #: The squared weights, or ``None`` until kept.
        self.squares = _grid(dense.get("fSumw2"), self.cells, np.float64)

    @classmethod
    def booked(cls, held: str, named: dict[str, Any], rows: list[dict[str, Any]]) -> Any:
        """A new, empty one of array class ``held`` over these axes."""
        classname = f"THnT<{_ELEMENTS[held]}>"
        return cls(classname, {"THn": {"THnBase": {"TNamed": named, "fAxes": rows}}})

    def __repr__(self) -> str:
        return f"<{self.classname} {self.name!r} of {self.dimensions} dimensions>"

    def count(self) -> int:
        return math.prod(self.cells)

    def bin(self, coordinates: Sequence[int], allocate: bool = False) -> int:
        """``GetBin``: the cell's number in the grid, the last axis fastest."""
        return int(np.ravel_multi_index(tuple(int(c) for c in coordinates), self.cells))

    def coordinates_of(self, bin: int) -> tuple[int, ...]:
        return tuple(int(c) for c in np.unravel_index(int(bin), self.cells))

    def _data(self) -> np.ndarray[Any, Any]:
        if self.data is None:
            self.data = np.zeros(self.count(), dtype=DTYPES[self.held])
        return self.data

    def _squares(self) -> np.ndarray[Any, Any]:
        if self.squares is None:
            self.squares = np.zeros(self.count(), dtype=np.float64)
        return self.squares

    def content(self, bin: int) -> float:
        return 0.0 if self.data is None else float(self.data[bin])

    def fill_bin(self, bin: int, weight: float) -> None:
        """``FillBin``: the weight, cast to the cells' type first, added - as
        ``TNDArrayT::AddAt`` adds it."""
        data = self._data()
        data[bin] += data.dtype.type(caster(self.held)(weight))
        if self.errors:
            self._squares()[bin] += weight * weight
        self.count_fill(weight)

    def add_content(self, bin: int, value: float) -> None:
        data = self._data()
        data[bin] += data.dtype.type(caster(self.held)(value))

    def set_content(self, bin: int, value: float) -> None:
        """``SetBinContent``: the cell set, the entries left alone, as ``THn``'s does."""
        self._data()[bin] = caster(self.held)(value)

    def error2(self, bin: int) -> float:
        if not self.errors:
            return self.content(bin)
        return 0.0 if self.squares is None else float(self.squares[bin])

    def enable_errors(self) -> None:
        """``Sumw2``: errors kept from now on, each cell's squares its content so far."""
        if not self.errors:
            self.tsumw2 = 0.0
        self.squares = self._data().astype(np.float64)

    def set_error2(self, bin: int, value: float) -> None:
        if not self.errors:
            self.enable_errors()
        self._squares()[bin] = value

    def add_error2(self, bin: int, value: float) -> None:
        self._squares()[bin] += value

    def reset(self) -> None:
        """``THn::Reset``: every cell emptied - and the sums left, as ROOT leaves them."""
        if self.data is not None:
            self.data[:] = 0
        if self.squares is not None:
            self.squares[:] = 0.0

    def filled(
        self,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
        coordinates = np.stack(np.unravel_index(np.arange(self.count()), self.cells), axis=1)
        values = np.zeros(self.count()) if self.data is None else self.data.astype(np.float64)
        squares = None
        if self.errors:
            squares = self.squares if self.squares is not None else np.zeros(self.count())
        return coordinates.astype(np.int64), values, squares

    @property
    def members(self) -> dict[str, Any]:
        """What it is written as: ``THn``'s squared weights, then the contents."""
        sizes = np.asarray([math.prod(self.cells[d:]) for d in range(self.dimensions)] + [1])
        empty = np.zeros(0)
        return {
            "THn": {
                "THnBase": self.base_members(),
                "fSumw2": _nd_array(sizes, self.squares if self.squares is not None else empty),
            },
            "fArray": _nd_array(sizes, self.data if self.data is not None else empty),
        }


def _nd_array(sizes: np.ndarray[Any, Any], data: np.ndarray[Any, Any]) -> dict[str, Any]:
    """A ``TNDArrayT``'s members: the sizes of its sub-grids, then its cells."""
    return {"TNDArray": {"TObject": {}, "fSizes": sizes.astype(np.int64)}, "fData": data}


def _grid(array: Any, shape: tuple[int, ...], dtype: Any) -> np.ndarray[Any, Any] | None:
    """The cells of a ``TNDArrayT`` read, or ``None`` for one never written to."""
    if not isinstance(array, dict):
        return None
    data = np.asarray(array.get("fData") if array.get("fData") is not None else ())
    if len(data) != math.prod(shape):
        return None
    return data.astype(dtype)
