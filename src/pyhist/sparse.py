"""Sparse histograms: many dimensions, and only the bins something fell into.

A ``THnSparse`` keeps no array of bins, because in ten dimensions that array
would not fit in any machine. It keeps the bins that were filled instead, in
chunks: each bin's coordinates packed into as few bits as its axes need, and
beside them a flat array of what is in each. A bin's number is the order it
was first filled in, and its coordinates, packed, are how it is found again.

This reads those chunks, fills a histogram the way ROOT does - the same bin
numbers, the same chunks, the same rounding of each content to the array's
type - and hands back the members ROOT writes it as. The grid is left to
:meth:`to_dense`, which is there for a histogram small enough to have one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from pycppstd.contraction import fmuladd

from . import errors as _errors
from .hist import Axis
from .ndhist import DTYPES, NDHistogram, Part, caster, plain

__all__ = ["CHUNK_SIZE", "SPARSE", "SparseHistogram"]

#: The array types a sparse histogram keeps its contents in, by the letter
#: ROOT's typedef for each ends with: ``THnSparseD`` is ``THnSparseT<TArrayD>``.
_CONTENTS = {"D": "TArrayD", "F": "TArrayF", "L": "TArrayL64", "I": "TArrayI", "S": "TArrayS"}
_CONTENTS["C"] = "TArrayC"
#: What files written before ``THnSparseL`` held ``TArrayL64`` call that class, and what
#: ROOT reads it as now (GitHub issue 15874).
_RENAMED = {"THnSparseT<TArrayL>": "THnSparseT<TArrayL64>"}

#: The sparse histograms classes, as a key names them and as the typedef does.
SPARSE = tuple(f"THnSparseT<{held}>" for held in _CONTENTS.values()) + tuple(
    f"THnSparse{letter}" for letter in _CONTENTS
) + tuple(_RENAMED)

#: The most cells :meth:`SparseHistogram.to_dense` will lay out, which is
#: eighty megabytes of doubles: past that the grid is the thing the sparse
#: layout exists to avoid.
DENSE_LIMIT = 10_000_000

#: How many bins a chunk holds: ``THnSparse``'s default ``chunksize``, ``1024 * 16``.
CHUNK_SIZE = 1024 * 16
#: The bytes of one ``THnSparseArrayChunk`` on a 64-bit machine: a ``TObject``'s sixteen,
#: three ints and three pointers - which ``GetSparseFractionMem`` counts per chunk.
CHUNK_BYTES = 56
#: The bytes of one entry of the ``TExMap`` a bin is found through: three ``Long64_t``.
MAP_BYTES = 24


def _bits(count: int) -> int:
    """How many bits a coordinate of ``count`` values needs, as ROOT counts them."""
    return max(int(count).bit_length(), 1)


def _find(row: dict[str, Any], name: str) -> Any:
    """A member, wherever the class or one of the bases it is built on keeps it."""
    if name in row:
        return row[name]
    for value in row.values():
        if isinstance(value, dict):
            found = _find(value, name)
            if found is not None:
                return found
    return None


def _unpack(packed: np.ndarray[Any, Any], widths: list[int]) -> np.ndarray[Any, Any]:
    """Every bin's coordinates, out of the bytes they were packed into.

    ROOT packs each bin's coordinates little end first, one axis after
    another, each in just enough bits for its bins and the two at the ends,
    and rounds the whole up to a byte. So each axis's coordinate is a run of
    bits starting part way into one byte, and is put back together from the
    bytes that run covers.
    """
    columns = []
    offset = 0
    for width in widths:
        first, last = offset // 8, (offset + width - 1) // 8
        value = np.zeros(len(packed), dtype=np.int64)
        for place in range(first, last + 1):
            value |= packed[:, place].astype(np.int64) << (8 * (place - first))
        columns.append((value >> (offset % 8)) & ((1 << width) - 1))
        offset += width
    return np.stack(columns, axis=1)


def _held_by(classname: str) -> str:
    """The array class a sparse histogram of ``classname`` keeps its contents in."""
    if classname.startswith("THnSparseT<"):
        return classname[len("THnSparseT<") : -1]
    return _CONTENTS.get(classname[-1:], "TArrayD")


class SparseHistogram(NDHistogram):
    """A ``THnSparse``: axes, and the bins along them that hold something.

        >>> sparse = f["hn"]                            # doctest: +SKIP
        >>> sparse.coordinates()[:2], sparse.values()[:2]
        (array([[3, 0, 7], [4, 1, 7]]), array([2., 1.]))

    :meth:`coordinates` is one row per filled bin, a column per axis, counted
    from zero the way :class:`~.hist.Histogram` counts - so ``-1`` is the
    underflow and ``len(axis)`` the overflow - and :meth:`values` is what is
    in each of them, in the same order: the order they were first filled in.
    """

    def __init__(self, classname: str, members: dict[str, Any]) -> None:
        axes, chunks = _find(members, "fAxes"), _find(members, "fBinContent")
        if axes is None or chunks is None:
            raise _errors.format_error(f"a {classname} was written without its axes or its bins")
        classname = _RENAMED.get(classname, classname)
        super().__init__(classname, dict(_find(members, "TNamed") or {}), plain(axes))
        self._read_sums(_find(members, "THnBase") or members)
        #: The array class the contents are kept in.
        self.held = _held_by(classname)
        #: How many bins each chunk holds.
        self.chunk_size = int(_find(members, "fChunkSize") or CHUNK_SIZE)
        self._cast = caster(self.held)
        self._place()
        self._read_bins(plain(chunks))

    def _read_bins(self, chunks: list[dict[str, Any]]) -> None:
        """The bins the chunks keep, numbered in the order they are kept in."""
        self._keys: dict[int, int] = {}
        self._bins: list[tuple[int, ...]] = []
        coordinates, values, squares = _filled(chunks, self.widths)
        for coordinate in coordinates.tolist():
            self._add_bin(tuple(coordinate))
        self._values: list[float] = [float(value) for value in values.tolist()]
        self._squares: list[float] | None = None
        if squares is not None:
            self._squares = [float(square) for square in squares.tolist()]

    @classmethod
    def booked(
        cls, held: str, named: dict[str, Any], rows: list[dict[str, Any]],
        chunk_size: int = CHUNK_SIZE,
    ) -> SparseHistogram:  # fmt: skip
        """A new, empty one of array class ``held`` over these axes."""
        members = {"TNamed": named, "fAxes": rows, "fBinContent": [], "fChunkSize": chunk_size}
        return cls(f"THnSparseT<{held}>", members)

    def _place(self) -> None:
        """Where each axis's coordinate goes among a bin's packed bits."""
        #: The bits each axis's coordinate takes.
        self.widths = [_bits(int(row["fNbins"]) + 2) for row in self.rows]
        self._offsets = [sum(self.widths[:d]) for d in range(len(self.widths))]
        #: The bytes one bin's coordinates take: ``fSingleCoordinateSize``.
        self.coordinate_size = (sum(self.widths) + 7) // 8

    def __repr__(self) -> str:
        return (
            f"<{self.classname} {self.name!r} of {len(self.rows)} dimensions, "
            f"{len(self)} bins filled>"
        )

    def __len__(self) -> int:
        """How many bins hold something, which is all a sparse histogram keeps."""
        return len(self._values)

    # -- what the reader always answered ---------------------------------------------------

    @property
    def axes(self) -> tuple[Axis, ...]:
        """One :class:`~.hist.Axis` per dimension, in the order they were declared."""
        return tuple(Axis(row) for row in self.rows)

    @axes.setter
    def axes(self, value: Sequence[Axis]) -> None:
        self.rows = [axis._row for axis in value]

    def coordinates(self) -> np.ndarray[Any, Any]:
        """The bin each filled bin is, one row of ``len(axes)`` indices per bin."""
        return self._coordinates() - 1

    def _coordinates(self) -> np.ndarray[Any, Any]:
        return np.asarray(self._bins, dtype=np.int64).reshape(len(self._bins), len(self.rows))

    def values(self) -> np.ndarray[Any, Any]:
        """What is in each filled bin, in the order :meth:`coordinates` gives them."""
        return np.asarray(self._values, dtype=np.float64)

    @property
    def weighted(self) -> bool:
        """Was it filled with weights, so that it keeps their squares too?"""
        return self._squares is not None

    def variances(self) -> np.ndarray[Any, Any]:
        """The sum of the squared weights in each filled bin, or its count without them."""
        return np.asarray(self._values if self._squares is None else self._squares, np.float64)

    def to_dense(self, flow: bool = False) -> np.ndarray[Any, Any]:
        """The bins as a grid, one dimension per axis, zero wherever nothing fell.

        Indexed the way :meth:`~.hist.Histogram.values` is; with ``flow`` each
        dimension gains the two bins at its ends. A grid of more than ten
        million cells is refused, because that is the size the sparse layout
        is there to keep out of memory.
        """
        widths = [n + 2 for n in self.shape]
        cells = math.prod(widths)
        if cells > DENSE_LIMIT:
            raise _errors.unsupported_error(
                f"{self.name!r} would be {cells} cells laid out densely, past the "
                f"{DENSE_LIMIT} this will make; read coordinates() and values() instead"
            )
        grid = np.zeros(widths, dtype=np.float64)
        np.add.at(grid, tuple(self._coordinates().T), self.values())
        if flow:
            return grid
        return grid[(slice(1, -1),) * len(widths)].copy()

    # -- the bins, by number -----------------------------------------------------------------

    def _key(self, coordinates: Sequence[int]) -> int:
        """A bin's coordinates packed into one number, as ``SetBufferFromCoord`` packs them."""
        key = 0
        for value, offset in zip(coordinates, self._offsets, strict=False):
            key |= int(value) << offset
        return key

    def _add_bin(self, coordinates: tuple[int, ...]) -> int:
        bin = len(self._bins)
        self._keys[self._key(coordinates)] = bin
        self._bins.append(coordinates)
        return bin

    def count(self) -> int:
        """``GetNbins``: how many bins are filled."""
        return len(self._values)

    def bin(self, coordinates: Sequence[int], allocate: bool = False) -> int:
        """``GetBin``: the number of the bin at ``coordinates`` - made the next one if it is
        new and ``allocate`` says to, else ``-1``."""
        found = self._keys.get(self._key(coordinates))
        if found is not None:
            return found
        if not allocate:
            return -1
        made = self._add_bin(tuple(int(c) for c in coordinates))
        self._values.append(0.0)
        if self._squares is not None:
            self._squares.append(0.0)
        return made

    def coordinates_of(self, bin: int) -> tuple[int, ...] | None:
        """Bin ``bin``'s coordinates, flow bins counted - ``None`` for no such bin."""
        return self._bins[bin] if 0 <= bin < len(self._bins) else None

    def content(self, bin: int) -> float:
        return self._values[bin] if 0 <= bin < len(self._values) else 0.0

    def fill_bin(self, bin: int, weight: float) -> None:
        """``FillBin``: ``AddBinContent`` on the chunk - the sum in double, then cast, and the
        square added in one fused rounding where ROOT's compiler emits one."""
        self._values[bin] = self._cast(weight + self._values[bin])
        if self._squares is not None:
            self._squares[bin] = fmuladd(weight, weight, self._squares[bin])
        self.count_fill(weight)

    def add_content(self, bin: int, value: float) -> None:
        self._values[bin] = self._cast(value + self._values[bin])

    def set_content(self, bin: int, value: float) -> None:
        """``SetBinContent``: the bin set, and one more entry, as ``THnSparse``'s counts it."""
        self._values[bin] = self._cast(value)
        self.entries += 1.0

    def error2(self, bin: int) -> float:
        """``GetBinError2``: the squared weights - or, kept none, the content."""
        if not self.errors:
            return self.content(bin)
        if self._squares is None or not 0 <= bin < len(self._squares):
            return 0.0
        return self._squares[bin]

    def enable_errors(self) -> None:
        """``Sumw2``: squared weights kept from now on, each bin's its content so far."""
        if self.errors:
            return
        self.tsumw2 = 0.0
        self._squares = list(self._values)

    def set_error2(self, bin: int, value: float) -> None:
        self.enable_errors()
        assert self._squares is not None
        self._squares[bin] = float(value)

    def add_error2(self, bin: int, value: float) -> None:
        self.enable_errors()
        assert self._squares is not None
        self._squares[bin] += float(value)

    def reset(self) -> None:
        """``Reset``: no bins and no sums - but the sums along each axis kept, as ROOT's."""
        self._keys, self._bins, self._values = {}, [], []
        self._squares = None
        self.reset_sums()

    def filled(
        self,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
        squares = None if self._squares is None else np.asarray(self._squares, np.float64)
        return self._coordinates(), self.values(), squares

    # -- how much it holds -----------------------------------------------------------------

    def chunks(self) -> int:
        """``GetNChunks``: how many chunks the filled bins take."""
        return -(-len(self._values) // self.chunk_size)

    def fraction_bins(self) -> float:
        """``GetSparseFractionBins``: the filled bins over every bin there could be."""
        return len(self._values) / math.prod(float(n + 2) for n in self.shape)

    def fraction_memory(self) -> float:
        """``GetSparseFractionMem``: the bytes the bins take over those of a dense array, as
        ROOT counts them; ``-1`` with nothing filled, which leaves the type unknown."""
        if not self._values:
            return -1.0
        element = np.dtype(DTYPES[self.held]).itemsize
        each = element + self.coordinate_size + (8 if self._squares is not None else 0)
        size = self.chunks() * (self.chunk_size * each + CHUNK_BYTES)
        size += MAP_BYTES * len(self._values)
        return float(size / math.prod(float(n + 2) for n in self.shape) / element)

    # -- written ---------------------------------------------------------------------------

    @property
    def members(self) -> dict[str, Any]:
        """What it is written as: ``THnBase``, then the chunks of packed coordinates."""
        return {
            "THnSparse": {
                "THnBase": self.base_members(),
                "fChunkSize": self.chunk_size,
                "fFilledBins": len(self._values),
                "fBinContent": [Part("THnSparseArrayChunk", chunk) for chunk in self._chunks()],
            }
        }

    def _chunks(self) -> list[dict[str, Any]]:
        """Each chunk as ``THnSparseArrayChunk`` writes it: the coordinates of the bins it
        holds, and contents as long as the chunk is, whether filled or not."""
        made = []
        dtype = DTYPES[self.held]
        for start in range(0, len(self._values), self.chunk_size):
            stop = min(start + self.chunk_size, len(self._values))
            content = np.zeros(self.chunk_size, dtype=dtype)
            content[: stop - start] = self._values[start:stop]
            packed = b"".join(
                self._key(bin).to_bytes(self.coordinate_size, "little")
                for bin in self._bins[start:stop]
            )
            chunk = {
                "TObject": {},
                "fSingleCoordinateSize": self.coordinate_size,
                "fCoordinatesSize": len(packed),
                "fCoordinates": np.frombuffer(packed, dtype=np.int8),
                "fContent": Part(self.held, content),
                "fSumw2": None,
            }
            if self._squares is not None:
                squares = np.zeros(self.chunk_size)
                squares[: stop - start] = self._squares[start:stop]
                chunk["fSumw2"] = Part("TArrayD", squares)
            made.append(chunk)
        return made


def _filled(
    chunks: list[dict[str, Any]], widths: list[int]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
    """Every chunk's bins, one after another: coordinates, contents, squared weights.

    The squared weights are ``None`` unless every chunk kept them, which is
    what a histogram filled without weights looks like.
    """
    parts = [_chunk(chunk, widths) for chunk in chunks]
    if not parts:
        return np.zeros((0, len(widths)), np.int64), np.zeros(0), None
    squares = [part[2] for part in parts]
    variances = None if any(one is None for one in squares) else np.concatenate(squares)
    coordinates = np.concatenate([part[0] for part in parts])
    return coordinates, np.concatenate([part[1] for part in parts]), variances


def _chunk(
    chunk: dict[str, Any], widths: list[int]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
    """One ``THnSparseArrayChunk``: its bins' coordinates, contents and squared weights."""
    size = int(chunk["fSingleCoordinateSize"])
    need = (sum(widths) + 7) // 8
    if size != need:
        raise _errors.format_error(
            f"a sparse histogram's bins are {size} bytes of coordinates each where its "
            f"axes need {need}, so its bins cannot be told apart"
        )
    content = getattr(chunk.get("fContent"), "members", chunk.get("fContent"))
    contents = np.asarray(content if content is not None else ())
    raw = np.asarray(chunk["fCoordinates"], dtype=np.int8).view(np.uint8)
    count = len(raw) // size
    if len(contents) < count:
        raise _errors.format_error(
            f"a sparse histogram's chunk has {count} bins and contents for {len(contents)}"
        )
    squares = getattr(chunk.get("fSumw2"), "members", chunk.get("fSumw2"))
    variances = None if squares is None else np.asarray(squares, dtype=np.float64)[:count]
    coordinates = _unpack(raw[: count * size].reshape(count, size), widths)
    return coordinates, contents[:count].astype(np.float64), variances
