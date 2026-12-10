"""Projections of histograms whose axes have ranges set on them, against ROOT 6.40.04.

Every number asserted here is one ROOT printed: a macro filled the same histograms from the
same pattern - no random stream in it - set the same ranges with ``TAxis::SetRange``, and
printed each projection's axis, entries, ``GetStats`` and every cell, flow bins and all.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyhist import Histogram, UnsupportedFeatureError
from pyhist.moments import statistics


def _cube(weighted: bool = False, ranged: bool = False) -> Histogram:
    """ROOT's ``TH3("cube", ...)`` of 5 by 4 by 3 bins, filled four hundred times."""
    made = Histogram.book("cube", (5, 0.0, 1.0), (4, 0.0, 2.0), (3, -1.0, 1.0), title="cube")
    if weighted:
        made.sumw2()
    for i in range(400):
        x = abs(math.sin(0.37 * i)) * 1.2 - 0.1
        y = abs(math.cos(0.53 * i)) * 2.4 - 0.2
        z = math.sin(0.71 * i) * 1.2
        made.fill(x, y, z, weight=0.5 + (i % 3) if weighted else None)
    if ranged:
        for axis, bins in zip(made.axes, ((2, 4), (2, 3), (1, 2)), strict=True):
            axis.set_range(*bins)
    return made


def _plane(weighted: bool = False, ranged: bool = False) -> Histogram:
    """ROOT's ``TH2D("plane", ...)`` of 6 by 4 bins, filled three hundred times."""
    made = Histogram.book("plane", (6, 0.0, 3.0), (4, -1.0, 1.0), title="plane")
    if weighted:
        made.sumw2()
    for i in range(300):
        x = abs(math.sin(0.41 * i)) * 3.6 - 0.3
        y = math.sin(0.67 * i) * 1.2
        made.fill(x, y, weight=0.25 + (i % 4) if weighted else None)
    if ranged:
        made.axes[0].set_range(2, 5)
        made.axes[1].set_range(2, 3)
    return made


def _cells(made: Histogram) -> list[float]:
    """Every cell in ROOT's order, the first axis fastest."""
    return [float(cell) for cell in made.values(flow=True).ravel(order="F")]


def _stats(made: Histogram, count: int) -> list[float]:
    return statistics(made)[:count]


def test_a_range_is_set_and_taken_off_as_root_sets_it() -> None:
    axis = Histogram.book("h", (5, 0.0, 1.0)).axes[0]
    assert axis.range is None
    axis.set_range(2, 4)
    assert axis.range == (2, 4)
    axis.set_range(0, 99)  # a flow bin at either end is in the range, and nothing past it
    assert axis.range == (0, 6)
    for first, last in ((0, 0), (4, 2), (-3, -1), (7, 9)):
        axis.set_range(2, 4)
        axis.set_range(first, last)
        assert axis.range is None, (first, last)


def test_a_kept_axis_is_binned_over_its_range_alone_and_nothing_outside_is_filled() -> None:
    made = _cube(ranged=True).projection("x")
    axis = made.axes[0]
    assert (axis.nbins, axis.low, axis.high) == (3, 0.2, 0.8)
    assert _cells(made) == [0.0, 5.0, 7.0, 8.0, 0.0]
    assert made.entries == 20.0
    assert _stats(made, 4) == pytest.approx([20.0, 20.0, 10.6, 6.12], rel=1e-12)


def test_the_original_axis_is_kept_whole_when_asked_and_only_the_range_is_filled() -> None:
    made = _cube(ranged=True).projection("x", original=True)
    assert (made.axes[0].nbins, made.axes[0].low, made.axes[0].high) == (5, 0.0, 1.0)
    assert _cells(made) == [0.0, 0.0, 5.0, 7.0, 8.0, 0.0, 0.0]
    assert made.entries == 20.0
    flat = _plane(ranged=True).projection("x", original=True)
    assert _cells(flat) == [0.0, 0.0, 8.0, 8.0, 9.0, 8.0, 0.0, 0.0]


def test_two_kept_axes_are_each_cut_to_their_range() -> None:
    made = _cube(ranged=True).projection("xy")  # ROOT's Project3D("yx")
    assert [(axis.nbins, axis.low, axis.high) for axis in made.axes] == [
        (3, 0.2, 0.8), (2, 0.5, 1.5)
    ]  # fmt: skip
    assert _cells(made) == [0, 0, 0, 0, 0, 0, 2, 4, 3, 0, 0, 3, 3, 5, 0, 0, 0, 0, 0, 0]
    assert made.entries == 20.0
    assert _stats(made, 7) == pytest.approx([20, 20, 10.6, 6.12, 20.5, 22.25, 10.9], rel=1e-12)


def test_a_summed_axis_is_summed_over_its_range_unless_bins_are_asked_for() -> None:
    cube = _cube(ranged=True)
    everything = cube.projection("x", None, {"y": (0, 5), "z": (0, 4)})  # ROOT's ProjectionX()
    assert _cells(everything) == [0.0, 45.0, 49.0, 59.0, 0.0]
    assert everything.entries == 153.0
    assert _stats(everything, 4) == pytest.approx([153, 153, 79.3, 45.21], rel=1e-12)
    cut = cube.projection("x", None, {"y": (2, 3), "z": (0, 2)})
    assert _cells(cut) == [0.0, 8.0, 9.0, 10.0, 0.0]
    assert cut.entries == 27.0
    along = cube.projection("z", None, {"x": (1, 5), "y": (1, 4)})
    assert (along.axes[0].nbins, along.axes[0].low) == (2, -1.0)
    assert along.axes[0].high == pytest.approx(1 / 3, rel=1e-15)
    assert _cells(along) == [0.0, 50.0, 38.0, 0.0]
    assert _stats(along, 4) == pytest.approx([88, 88, -100 / 3, 200 / 9], rel=1e-12)


def test_the_underflow_and_the_overflow_are_left_out_of_what_is_summed_when_asked() -> None:
    cube = _cube()
    made = cube.projection("x", flow=(False, True))  # ROOT's Project3D("xNUF")
    assert _cells(made) == [18.0, 31.0, 35.0, 38.0, 45.0, 61.0, 82.0]
    assert made.entries == 310.0  # the total rounded: a flow bin left out, the entries are not kept
    assert _stats(made, 4) == pytest.approx([210, 210, 119, 84.42], rel=1e-12)
    both = cube.projection("yz", flow=(False, False))  # ROOT's Project3D("zyNUFNOF")
    assert _cells(both) == [
        3, 11, 3, 5, 10, 19, 0, 5, 10, 15, 20, 12, 3, 9, 6,
        9, 14, 10, 6, 10, 7, 7, 6, 23, 2, 2, 9, 9, 17, 10,
    ]  # fmt: skip
    assert both.entries == 118.0  # the effective entries of the bins on the axes, rounded


def test_errors_asked_for_are_kept_and_the_entries_are_then_the_effective_ones() -> None:
    plain = _cube()
    made = plain.projection("y", None, {"x": (0, 6), "z": (0, 4)}, errors=True)
    assert _cells(made) == [20.0, 56.0, 56.0, 67.0, 95.0, 106.0]
    assert made.variances(flow=True) is not None
    assert made.entries == 274.0  # of 400 fills, those on the axis
    assert plain.projection("y", None, {"x": (0, 6), "z": (0, 4)}).entries == 400.0


def test_a_weighted_cube_in_range_projects_to_roots_cells_entries_and_sums() -> None:
    made = _cube(weighted=True, ranged=True).projection("xz")  # ROOT's Project3D("zx")
    assert _cells(made) == [0, 0, 0, 0, 0, 0, 6, 4.5, 8.5, 0, 0, 0.5, 8, 4.5, 0, 0, 0, 0, 0, 0]
    assert made.entries == pytest.approx(16.25396825, rel=1e-9)
    assert _stats(made, 7) == pytest.approx(
        [32, 63, 17.3, 10.08, -38 / 3, 76 / 9, -20 / 3], rel=1e-12
    )
    whole = _cube(weighted=True).projection("y")
    assert _cells(whole) == [31.0, 92.0, 86.0, 88.5, 133.5, 168.0]
    assert whole.entries == pytest.approx(210.3879027, rel=1e-9)
    assert _stats(whole, 4) == pytest.approx([400, 760.5, 431.75, 601.25], rel=1e-12)


def test_a_plane_in_range_projects_within_it_and_hands_on_the_sums_of_its_range() -> None:
    plane = _plane(ranged=True)
    made = plane.projection("x")
    assert (made.axes[0].nbins, made.axes[0].low, made.axes[0].high) == (4, 0.5, 2.5)
    assert _cells(made) == [0.0, 8.0, 8.0, 9.0, 8.0, 0.0]
    assert made.entries == 33.0
    assert _stats(made, 4) == pytest.approx([33, 33, 49.75, 85.0625], rel=1e-12)
    # every bin of y and none of its flow: ROOT keeps the plane's own sums, which a range on
    # its axes makes the sums of the bins in range - not of the 78 entries projected
    every = plane.projection("x", None, {"y": (1, 4)})
    assert _cells(every) == [0.0, 18.0, 18.0, 22.0, 20.0, 0.0]
    assert every.entries == 78.0
    assert _stats(every, 4) == pytest.approx([33, 33, 49.75, 85.0625], rel=1e-12)


def test_a_weighted_plane_in_range_keeps_its_errors_along_y() -> None:
    made = _plane(weighted=True, ranged=True).projection("y", errors=True)
    assert (made.axes[0].nbins, made.axes[0].low, made.axes[0].high) == (2, -0.5, 0.5)
    assert _cells(made) == [0.0, 32.25, 28.0, 0.0]
    assert made.entries == pytest.approx(24.19033736, rel=1e-9)
    assert _stats(made, 4) == pytest.approx([60.25, 150.0625, -1.0625, 3.765625], rel=1e-12)
    assert np.sqrt(made.variances(flow=True)) == pytest.approx([0, 9.22293, 8.06226, 0], rel=1e-5)


def test_the_sums_of_a_histogram_in_range_are_those_of_the_bins_in_range() -> None:
    plane = _plane()
    whole = _stats(plane, 2)
    plane.axes[0].set_range(2, 5)
    plane.axes[1].set_range(2, 3)
    assert _stats(plane, 4) == pytest.approx([33, 33, 49.75, 85.0625], rel=1e-12)
    for axis in plane.axes:
        axis.set_range()
    assert _stats(plane, 2) == whole


def test_a_label_stays_with_its_bin_when_the_axis_is_cut_to_a_range() -> None:
    plane = _plane()
    plane._core["fXaxis"]["_labels"] = {"2": "two", "5": "five", "6": "six"}
    assert plane.projection("x").axes[0].labels == {2: "two", 5: "five", 6: "six"}
    plane.axes[0].set_range(2, 5)
    assert plane.projection("x").axes[0].labels == {1: "two", 4: "five"}
    # the axis kept whole keeps every label, those of the bins left empty too
    whole = plane.projection("x", original=True).axes[0].labels
    assert whole == {2: "two", 5: "five", 6: "six"}


def test_an_uneven_axis_is_cut_to_the_edges_of_its_range() -> None:
    made = Histogram.book("u", [0.0, 1.0, 3.0, 4.0, 8.0], (2, 0.0, 1.0))
    made.fill(np.array([0.5, 2.0, 2.5, 3.5, 5.0]), np.array([0.25, 0.25, 0.75, 0.75, 0.25]))
    made.axes[0].set_range(2, 3)
    projected = made.projection("x")
    assert projected.axes[0].edges().tolist() == [1.0, 3.0, 4.0]
    assert _cells(projected) == [0.0, 2.0, 1.0, 0.0]


def test_a_range_of_nothing_but_a_flow_bin_is_refused_for_the_axis_kept() -> None:
    cube = _cube()
    overflow = _cells(cube.projection("y", None, {"x": (6, 6)}))
    cube.axes[0].set_range(6, 6)
    with pytest.raises(UnsupportedFeatureError, match="holds none of its 5 bins"):
        cube.projection("x")
    assert _cells(cube.projection("y")) == overflow  # summed, the same range is one bin


def test_a_range_bit_set_by_hand_with_no_bins_named_is_every_bin_to_a_projection() -> None:
    plane = _plane()
    plain = _cells(plane.projection("x", None, {"y": (1, 4)}))
    plane.axes[1].set_range(1, 4)
    plane._core["fYaxis"]["fFirst"] = plane._core["fYaxis"]["fLast"] = 0
    assert plane.axes[1].range == (0, 0)
    assert _cells(plane.projection("x")) == plain
