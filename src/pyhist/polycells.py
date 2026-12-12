"""Which of a ``TH2Poly``'s bins each cell of its search grid lists: ROOT's own partition.

A fill looks only at the bins listed in the cell its point falls in, so a bin left out of a
cell it reaches into loses the points there to ``fOverflow[4]``. ROOT's test of an edge against
a cell leaves out a few - an edge that cuts a corner, going from within the cell's width to
beside it, is not seen - and its contents show it. This follows that test edge by edge.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

__all__ = ["Grid", "Rectangle", "cells_of", "inside"]

#: A cell, as ``left, right, bottom, top``.
Rectangle = tuple[float, float, float, float]
#: The cells along each axis, where the first starts and how wide each is.
Grid = tuple[int, int, float, float, float, float]

#: Which of a rectangle's four numbers are the corner ``(left or right, bottom or top)``.
LB, LT, RB, RT = (0, 2), (0, 3), (1, 2), (1, 3)
#: ``IsIntersectingPolygon`` of an edge from one side of a cell to above, below or beside it:
#: the corner that makes a triangle with the edge, and the corners that, if one is in the
#: triangle, say the edge passes the cell by. Keyed by the side the edge starts on and by
#: where it ends (``1T``, ``1B``) or, ending level with the cell, starts (``0T``, ``0B``).
PASSED = {
    ("L", "1T"): (LB, (LT, RB)), ("L", "1B"): (LT, (LB, RT)),
    ("L", "0T"): (LB, (RT,)), ("L", "0B"): (LT, (RB,)),
    ("R", "1T"): (LB, (RB, LT)), ("R", "1B"): (LT, (LB, RT)),
    ("R", "0T"): (RB, (LT,)), ("R", "0B"): (RT, (LB,)),
}  # fmt: skip


def inside(xs: Any, ys: Any, x: float, y: float) -> bool:
    """``TMath::IsInside``: whether ``(x, y)`` is inside the polygon, by crossings."""
    odd = False
    j = len(xs) - 1
    for i in range(len(xs)):
        if (ys[i] < y <= ys[j]) or (ys[j] < y <= ys[i]):
            if xs[i] + (y - ys[i]) / (ys[j] - ys[i]) * (xs[j] - xs[i]) < x:
                odd = not odd
        j = i
    return odd


def _place(value: float, low: float, high: float, names: str) -> str:
    """Where a coordinate is of a cell's two ends: before, after - or ``M``, between them."""
    return names[0] if value <= low else names[1] if value >= high else "M"


def _crosses(ends: Sequence[float], cell: Rectangle) -> bool:
    """Whether one edge, not wholly to one side of the cell, is one ROOT sees cross it."""
    x0, y0, x1, y1 = ends
    across = _place(x0, cell[0], cell[1], "LR"), _place(x1, cell[0], cell[1], "LR")
    up = _place(y0, cell[2], cell[3], "BT"), _place(y1, cell[2], cell[3], "BT")
    within = (across[0] + up[0] == "MM") + (across[1] + up[1] == "MM")
    if within:
        return within == 1
    if "".join(across) == "MM" or "".join(up) == "MM":
        return True
    found = PASSED.get((across[0], f"1{up[1]}" if up[1] != "M" else f"0{up[0]}"))
    if found is None:
        return False  # it starts above or below the cell, and ROOT looks no further
    (third_x, third_y), corners = found
    xs, ys = (x0, x1, cell[third_x]), (y0, y1, cell[third_y])
    return not any(inside(xs, ys, cell[at[0]], cell[at[1]]) for at in corners)


class _Edges:
    """A polygon's edges as arrays, so that those all to one side are dropped together."""

    def __init__(self, xs: Sequence[float], ys: Sequence[float]) -> None:
        x, y = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        self.ends = np.column_stack([x[:-1], y[:-1], x[1:], y[1:]])
        self.low = np.column_stack([np.minimum(x[:-1], x[1:]), np.minimum(y[:-1], y[1:])])
        self.high = np.column_stack([np.maximum(x[:-1], x[1:]), np.maximum(y[:-1], y[1:])])

    def meet(self, cell: Rectangle) -> bool:
        """``IsIntersectingPolygon``: whether any edge crosses the cell."""
        left, right, bottom, top = cell
        near = np.flatnonzero(
            (self.high[:, 0] > left) & (self.low[:, 0] < right)
            & (self.high[:, 1] > bottom) & (self.low[:, 1] < top)
        )  # fmt: skip
        return any(_crosses(ends, cell) for ends in self.ends[near].tolist())


def _span(low: float, high: float, origin: float, step: float, count: int) -> range:
    """The cells along one axis a bin's box reaches, none before the first or past the last."""
    first, last = (int(np.floor((value - origin) / step)) for value in (low, high))
    return range(max(first, 0), min(last, count - 1) + 1)


def cells_of(polygons: Sequence[tuple[Any, Any]], box: Sequence[float], grid: Grid,
             holds: Callable[[float, float], bool]) -> list[tuple[int, int]]:  # fmt: skip
    """``AddBinToPartition``: the cells a bin is listed in - the one it is wholly within, or
    those its edges cross and those a corner of which it holds."""
    nx, ny, x0, y0, dx, dy = grid
    edges = [_Edges(x, y) for x, y in polygons]
    found: list[tuple[int, int]] = []
    for i in _span(box[0], box[1], x0, dx, nx):
        for j in _span(box[2], box[3], y0, dy, ny):
            cell = (x0 + i * dx, x0 + i * dx + dx, y0 + j * dy, y0 + j * dy + dy)
            if _wholly(box, cell):
                return [*found, (i, j)]
            if any(one.meet(cell) for one in edges) or _cornered(cell, holds):
                found.append((i, j))
    return found


def _wholly(box: Sequence[float], cell: Rectangle) -> bool:
    return box[0] >= cell[0] and box[1] <= cell[1] and box[3] <= cell[3] and box[2] >= cell[2]


def _cornered(cell: Rectangle, holds: Callable[[float, float], bool]) -> bool:
    return any(holds(cell[at[0]], cell[at[1]]) for at in (LB, LT, RB, RT))
