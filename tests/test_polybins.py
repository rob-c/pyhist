"""What the bins of a ``TH2Poly`` hold a point, and where round the axes it is."""

from __future__ import annotations

import pytest

from pyhist.polybins import PolyBins


def square(low: float, high: float) -> list[tuple[list[float], list[float]]]:
    """A bin's one polygon: the square from ``low`` to ``high`` each way."""
    return [([low, high, high, low], [low, low, high, high])]


def overlapping() -> PolyBins:
    bins = PolyBins()
    bins.add(square(0.0, 2.0))
    bins.add(square(1.0, 3.0))
    return bins


def test_every_bin_holding_a_point_is_told_where_a_find_stops_at_the_first() -> None:
    bins = overlapping()
    assert bins.holding(1.5, 1.5) == [1, 2]
    assert bins.find(1.5, 1.5) == 1
    assert bins.holding(2.5, 2.5) == [2]
    assert bins.holding(2.5, 0.5) == []


def test_a_bin_is_asked_by_its_number_and_there_is_none_below_one() -> None:
    bins = overlapping()
    assert [bins.inside(number, 2.5, 2.5) for number in (-1, 0, 1, 2, 3)] == [
        False, False, False, True, False,
    ]  # fmt: skip


@pytest.mark.parametrize(("x", "y", "region"), [
    (-1, 4, -1), (1, 4, -2), (4, 4, -3), (-1, 1, -4), (1, 1, -5), (4, 1, -6),
    (-1, -1, -7), (1, -1, -8), (4, -1, -9),
])  # fmt: skip
def test_the_nine_regions_round_the_axes_are_numbered_as_they_lie(x, y, region) -> None:
    assert overlapping().region(x, y) == region
