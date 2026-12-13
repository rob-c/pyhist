"""The search grid of a ``TH2Poly``, against what ROOT 6.40.04's own partition answers."""

from __future__ import annotations

import pytest

from pyhist.polybins import PolyBins
from pyhist.polycells import _Edges, cells_of

#: An edge, and whether ``TH2Poly::IsIntersecting`` says it crosses the cell ``[0, 1]`` square.
EDGES = [
    ((-1, 0.5, 0.5, 2), 0), ((-1, 0.5, 0.5, -1), 0), ((-0.2, 2, 0.9, 0.5), 1),
    ((-0.2, -1, 0.9, 0.5), 1), ((2, 0.5, 0.5, 2), 1), ((2, 0.5, 0.5, -1), 1),
    ((1.2, 2, 0.1, 0.5), 1), ((1.2, -1, 0.1, 0.5), 1), ((-1, 0.5, 0.2, 5), 0),
    ((-1, 0.5, 0.2, -5), 0), ((-3, 2, 0.2, 0.9), 1), ((-3, -1, 0.2, 0.1), 1),
    ((2, 0.5, 0.9, 9), 1), ((2, 0.5, 0.9, -9), 1), ((-0.5, 0.5, 2, 1.4), 1),
    ((-0.5, -0.9, 2, 1.2), 1), ((0.2, 0.2, 0.8, 0.8), 0),
]  # fmt: skip


@pytest.mark.parametrize(("ends", "crosses"), EDGES)
def test_an_edge_crosses_a_cell_where_roots_test_says_so(ends, crosses):
    edges = _Edges([ends[0], ends[2]], [ends[1], ends[3]])
    assert edges.meet((0.0, 1.0, 0.0, 1.0)) == bool(crosses)


def test_an_edge_from_above_a_cell_to_beside_it_is_the_one_root_does_not_see():
    """It cuts the corner off, and the other way about ROOT sees it do so."""
    cell = (0.0, 1.0, 0.0, 1.0)
    assert not _Edges([0.5, 1.2], [1.2, 0.5]).meet(cell)
    assert _Edges([1.2, 0.5], [0.5, 1.2]).meet(cell)


def test_a_bin_is_listed_in_the_cells_its_edges_cross_and_those_it_covers():
    def nowhere(x, y):
        return False

    square = [([0.5, 0.5, 2.5, 2.5, 0.5], [0.5, 2.5, 2.5, 0.5, 0.5])]
    grid = (3, 3, 0.0, 0.0, 1.0, 1.0)
    ring = cells_of(square, (0.5, 2.5, 0.5, 2.5), grid, nowhere)
    assert len(ring) == 8 and (1, 1) not in ring
    every = cells_of(square, (0.5, 2.5, 0.5, 2.5), grid, lambda x, y: (x, y) == (1.0, 1.0))
    assert len(every) == 9
    small = [([1.2, 1.8, 1.5], [1.2, 1.2, 1.8])]
    assert cells_of(small, (1.2, 1.8, 1.2, 1.8), grid, nowhere) == [(1, 1)]


def test_a_point_is_found_whatever_the_number_of_cells_and_a_copy_keeps_that():
    bins = PolyBins((0.0, 4.0), (0.0, 4.0), False)
    bins.add([([0.3, 2.5, 3.7, 2.2, 0.1], [0.2, 1.4, 0.1, 3.9, 2.6])])
    assert (bins.steps, bins.find(2.0, 2.0), bins.find(3.9, 3.9)) == ((25, 25), 1, -5)
    bins.partition(9, 0)
    assert (bins.copy().steps, bins.find(2.0, 2.0)) == ((9, 1), 1)


def test_a_point_in_the_box_of_a_bin_of_islands_is_in_the_bin_only_on_one_of_them():
    """And is not looked for on an island whose own box it is outside of."""
    bins = PolyBins((0.0, 10.0), (0.0, 10.0), False)
    corners = [(1.0, 1.0), (7.0, 1.0), (1.0, 7.0), (7.0, 7.0)]
    bins.add([([x, x + 2, x + 1], [y, y, y + 2]) for x, y in corners])
    points = [(2.0, 1.5), (8.0, 2.0), (2.0, 8.0), (8.0, 8.5), (5.0, 1.5), (2.0, 5.0), (1.1, 2.9)]
    assert [bins.find(x, y) for x, y in points] == [1, 1, 1, 1, -5, -5, -5]
    tried = []
    for island in bins._outlines[0]:
        island.holds = lambda x, y, at=island.left: bool(tried.append(at))
    assert bins.find(8.0, 8.5) == -5 and tried == [7.0]
