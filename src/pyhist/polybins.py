"""``TH2Poly``'s bins: polygons of the plane, filled by which one a point falls in.

A bin is one polygon, or several (a country and its islands); a point is
in it by ``TMath::IsInside``'s crossing count, and a fill goes to the first
bin - in the order they were added - that holds it. Outside the axes'
range a fill goes to one of the eight regions round it, and inside the
range but in no bin to the ninth, ``fOverflow[4]``, as ROOT keeps them. A
histogram with no range given (``TH2Poly()``) widens its axes to hold each
bin as it is added - from a range of ``0..0``, so its axes always hold the
origin, as ROOT's do.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np

from .polycells import Grid, cells_of, inside

__all__ = ["PolyBins", "inside"]

#: The regions round a histogram's range, and the one within it outside every bin.
REGIONS = 9
#: The cells of the search grid, until ``ChangePartition``: those ROOT's constructor makes.
CELLS = (25, 25)


class _Outline:
    """One polygon, its edges sorted into bands of ``y``: :func:`inside`, for many points.

    A country's outline has hundreds of edges and a point's line crosses two or three of
    them; only the edges of the point's band can be crossed, and the count is the same.
    """

    def __init__(self, xs: Sequence[float], ys: Sequence[float]) -> None:
        self.left, self.right = min(xs), max(xs)
        self.low, self.high, self.count = min(ys), max(ys), max(1, len(xs) // 4)
        self.scale = self.count / ((self.high - self.low) or 1.0)
        self.bands: list[list[tuple[float, float, float, float]]] = [[] for _ in range(self.count)]
        j = len(xs) - 1
        for i in range(len(xs)):
            ends = sorted((self._band(ys[i]), self._band(ys[j])))
            for band in range(ends[0], ends[1] + 1):
                self.bands[band].append((xs[i], ys[i], xs[j], ys[j]))
            j = i

    def _band(self, y: float) -> int:
        return min(max(int((y - self.low) * self.scale), 0), self.count - 1)

    def holds(self, x: float, y: float) -> bool:
        """``TMath::IsInside`` of a point, by the crossings of its band's edges."""
        odd = False
        for xi, yi, xj, yj in self.bands[self._band(y)]:
            if ((yi < y <= yj) or (yj < y <= yi)) and xi + (y - yi) / (yj - yi) * (xj - xi) < x:
                odd = not odd
        return odd


class PolyBins:
    """The bins of a ``TH2Poly``, their contents, and the fills that missed them."""

    def __init__(self, xrange: Sequence[float] = (0.0, 0.0), yrange: Sequence[float] = (0.0, 0.0),
                 floating: bool = True) -> None:  # fmt: skip
        self.xrange, self.yrange = [float(v) for v in xrange], [float(v) for v in yrange]
        self.floating = floating
        self.polygons: list[list[tuple[list[float], list[float]]]] = []
        self.boxes = np.zeros((0, 4))
        self.contents = np.zeros(0)
        self.overflow = np.zeros(REGIONS)
        #: ``fTsumw, fTsumw2, fTsumwx, fTsumwx2, fTsumwy, fTsumwy2``, the entries, then
        #: ``fTsumwxy, fTsumwz, fTsumwz2`` - the moments ``GetStats`` reports, kept apart
        #: from the count of fills because a fill into a region adds to neither. Plain
        #: floats, not an array: a fill adds to them seven to ten times, and NumPy's
        #: scalar arithmetic is five times what a list slot costs.
        self.sums = [0.0] * 10
        #: ``fSumw2``: the sum of squared weights per bin and per region, laid out as ROOT
        #: lays it - the nine regions, then the bins - or ``None`` while no weight other
        #: than one has been filled, when an error is the root of the content, as ROOT's is.
        self.squares: np.ndarray[Any, Any] | None = None
        #: Which bins each cell of the search grid holds, built by :meth:`grid`.
        self._table: dict[tuple[int, int], tuple[int, ...]] | None = None
        #: The bins' boxes as plain tuples, for the fill that rejects a candidate with them.
        self._boxed: list[tuple[float, float, float, float]] = []
        #: The bins' polygons with their edges sorted, built with the table by :meth:`grid`.
        self._outlines: list[list[_Outline]] = []
        #: ``fCellX, fCellY``: how many cells the search grid has along each axis.
        self.steps = CELLS
        #: ``x0, y0, stepx, stepy, ncellsx, ncellsy``, built with the table by :meth:`grid`.
        self._fast: tuple[float, float, float, float, int, int] = (0.0, 0.0, 1.0, 1.0, 1, 1)

    def copy(self) -> PolyBins:
        """A copy of these bins, deep enough that neither histogram can move the other's."""
        made = PolyBins(self.xrange, self.yrange, self.floating)
        made.polygons = [[(list(x), list(y)) for x, y in polygons] for polygons in self.polygons]
        made.boxes, made.contents = self.boxes.copy(), self.contents.copy()
        made.overflow, made.sums = self.overflow.copy(), list(self.sums)
        made.squares = None if self.squares is None else self.squares.copy()
        made.steps = self.steps
        return made
    def add(self, polygons: Sequence[tuple[Any, Any]]) -> int:
        """A bin of these polygons - each ``(xs, ys)`` - and its number, from 1."""
        made = [([float(v) for v in x], [float(v) for v in y]) for x, y in polygons]
        xs = np.concatenate([np.asarray(x) for x, _ in made])
        ys = np.concatenate([np.asarray(y) for _, y in made])
        box = [xs.min(), xs.max(), ys.min(), ys.max()]
        if self.floating:
            self.range_of(box)
        self.polygons.append(made)
        self.boxes = np.vstack([self.boxes, box])
        self.contents = np.append(self.contents, 0.0)
        if self.squares is not None:
            self.squares = np.append(self.squares, 0.0)
        self._table = None
        return len(self.polygons)

    def range_of(self, box: Sequence[float]) -> None:
        """Widen the axes - a histogram given no range of its own - to hold this bin."""
        self.xrange = [min(self.xrange[0], box[0]), max(self.xrange[1], box[1])]
        self.yrange = [min(self.yrange[0], box[2]), max(self.yrange[1], box[3])]

    def slot(self, number: int) -> int:
        """Where a bin - or a region, numbered -1 to -9 - sits in :attr:`squares`."""
        return -number - 1 if number < 0 else REGIONS + number - 1

    def sumw2(self) -> np.ndarray[Any, Any]:
        """``TH1::Sumw2``: keep the squared weights, seeded with the errors so far.

        ROOT seeds them from the bin contents - before this the error of a bin is the
        root of its content - and only once something has been filled, which is why a
        histogram whose contents were all set by hand starts from zero.
        """
        if self.squares is None:
            squares = np.zeros(REGIONS + len(self.contents))
            if self.sums[6] > 0:
                squares[:REGIONS], squares[REGIONS:] = np.abs(self.overflow), np.abs(self.contents)
            self.squares = squares
        return self.squares

    def error(self, number: int) -> float:
        """``GetBinError``: the root of the squared weights kept, or of the content."""
        if self.squares is not None:
            return math.sqrt(float(self.squares[self.slot(number)]))
        return math.sqrt(abs(self.content(number)))

    def content(self, number: int) -> float:
        """A bin's content by number from 1, or a region's, numbered -1 to -9."""
        if number < 0:
            return float(self.overflow[-number - 1]) if -number <= REGIONS else 0.0
        return float(self.contents[number - 1]) if 0 < number <= len(self.contents) else 0.0

    def find(self, x: float, y: float) -> int:
        """The bin holding ``(x, y)``, or the region it fell in: -1..-9, -5 within the range.

        The region's number is worked out and the search grid's cell looked up here,
        rather than by a method of their own, and a candidate whose box does not hold
        the point is dropped before the crossing count is walked: a fill is the hottest
        method a ``TH2Poly`` has - a program fills one a million times over - and the
        calls and the wasted crossing counts cost more than the search does.
        """
        row = -1 if y > self.yrange[1] else -4 if y > self.yrange[0] else -7
        column = -2 if x > self.xrange[1] else -1 if x > self.xrange[0] else 0
        if row + column != -5:
            return row + column
        table = self._table if self._table is not None else self.grid()
        ox, oy, sx, sy, nx, ny = self._fast
        key = (min(max(int((x - ox) / sx), 0), nx - 1),
               min(max(int((y - oy) / sy), 0), ny - 1))  # fmt: skip
        return self._first(table.get(key, ()), x, y)

    def _first(self, candidates: Sequence[int], x: float, y: float) -> int:
        """The first of one cell's bins that holds ``(x, y)``, or -5 if none does.

        A bin's box is tested before its crossing count is walked, as no point outside
        a polygon's box can be inside the polygon: a cell holds about four boxes and
        the fill reaches the crossing count once rather than four times.
        """
        boxes = self._boxed
        for index in candidates:
            box = boxes[index]
            if box[0] <= x <= box[1] and box[2] <= y <= box[3]:
                if self._holds(index, x, y):
                    return index + 1
        return -5

    def holding(self, x: float, y: float) -> list[int]:
        """Every bin holding ``(x, y)``, in the order they were added: a point on the edge
        two bins share, or where they overlap, is in both, and a profile's fill - unlike a
        histogram's, which stops at the first - goes into each of them.

        A point outside the axes is looked for in the nearest cell of the search grid, as
        a point within them is in its own.
        """
        table = self._table if self._table is not None else self.grid()
        ox, oy, sx, sy, nx, ny = self._fast
        key = (min(max(int((x - ox) / sx), 0), nx - 1),
               min(max(int((y - oy) / sy), 0), ny - 1))  # fmt: skip
        boxes, found = self._boxed, []
        for index in table.get(key, ()):
            box = boxes[index]
            if box[0] <= x <= box[1] and box[2] <= y <= box[3] and self._holds(index, x, y):
                found.append(index + 1)
        return found

    def region(self, x: float, y: float) -> int:
        """The region round the axes ``(x, y)`` is in, -1 to -9: -5 is within them."""
        row = -1 if y > self.yrange[1] else -4 if y > self.yrange[0] else -7
        return row + (-2 if x > self.xrange[1] else -1 if x > self.xrange[0] else 0)

    def inside(self, number: int, x: float, y: float) -> bool:
        """Whether the bin of this number - there is one, from 1 - holds ``(x, y)``."""
        self.grid()
        return 0 < number <= len(self.polygons) and self._holds(number - 1, x, y)

    def partition(self, nx: int, ny: int) -> None:
        """``ChangePartition``: how many cells the search grid has along each axis."""
        self.steps, self._table = (max(1, int(nx)), max(1, int(ny))), None

    def grid(self) -> dict[tuple[int, int], tuple[int, ...]]:
        """Which bins each cell lists, built once and kept: ROOT's partition, bin by bin.

        A fill asks which bin holds a point, and a program asks it a million times over, so it
        looks only at the bins :mod:`pyhist.polycells` lists in the point's own cell.
        """
        if self._table is None:
            self._boxed = [tuple(box) for box in self.boxes.tolist()]
            self._outlines = [[_Outline(x, y) for x, y in one] for one in self.polygons]
            self._table = self._dealt(self._cells())
        return self._table

    def _cells(self) -> Grid:
        """The grid's cells over the axes, which :meth:`find` then looks points up in."""
        nx, ny = self.steps
        dx = (self.xrange[1] - self.xrange[0]) / nx or 1.0
        dy = (self.yrange[1] - self.yrange[0]) / ny or 1.0
        self._fast = (self.xrange[0], self.yrange[0], dx, dy, nx, ny)
        return nx, ny, self.xrange[0], self.yrange[0], dx, dy

    def _dealt(self, cells: Grid) -> dict[tuple[int, int], tuple[int, ...]]:
        """Each cell's bins, in the order they were added."""
        found: dict[tuple[int, int], list[int]] = {}
        for index, box in enumerate(self._boxed):
            for key in cells_of(self.polygons[index], box, cells, partial(self._holds, index)):
                found.setdefault(key, []).append(index)
        return {key: tuple(value) for key, value in found.items()}

    def _holds(self, index: int, x: float, y: float) -> bool:
        """Whether one of the bin's polygons holds the point. A country of a hundred islands
        has a box nearly any point near it is in, and each island one that hardly any is."""
        for outline in self._outlines[index]:
            if outline.left <= x <= outline.right and outline.low <= y <= outline.high:
                if outline.holds(x, y):
                    return True
        return False

    def moments(self, w: float, x: float, y: float) -> None:
        """One fill's moments: the weight, its square, and x's and y's, which only a fill
        inside a bin adds."""
        sums = self.sums
        sums[0] += w
        sums[1] += w * w
        sums[2] += w * x
        sums[3] += w * x * x
        sums[4] += w * y
        sums[5] += w * y * y
        sums[6] += 1

    def fill(self, x: float, y: float, w: float = 1.0) -> int:
        """``Fill``: ``w`` into the bin holding ``(x, y)`` - or its region - and its number."""
        if self.squares is None and w != 1.0:
            self.sumw2()  # the first weight that is not one, as ``TH2Poly::Fill`` starts them
        found = self.find(x, y)
        if found < 0:
            self.overflow[-found - 1] += w
        else:
            self.contents[found - 1] += w
            self.moments(w, x, y)
        if self.squares is not None:
            self.squares[self.slot(found)] += w * w
        return found
