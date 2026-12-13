"""Moments that count what fell off the axes, as a histogram's own flag or the one for all
of them says, beside what ROOT 6.40.04 prints of the same fills."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from pyhist import Histogram, Profile
from pyhist.arithmetic import reset_statistics
from pyhist.filling import count_flow, flow_counted
from pyhist.moments import central_moment, statistics

AXIS = (4, 0.0, 4.0)


@pytest.fixture
def counted() -> Iterator[None]:
    """The flag for every histogram on, for one test."""
    count_flow(True)
    yield
    count_flow(False)


def filled(one_by_one: bool) -> Histogram:
    """Weights 2, 3 and 1 at 1, 9 and -5: one on the axis and one off each end."""
    histogram = Histogram.book("h", AXIS)
    if one_by_one:
        for x, w in ((1.0, 2.0), (9.0, 3.0), (-5.0, 1.0)):
            histogram.fill_one((x,), w)
    else:
        histogram.fill(np.array([1.0, 9.0, -5.0]), weight=np.array([2.0, 3.0, 1.0]))
    return histogram


@pytest.mark.parametrize("one_by_one", [True, False])
def test_a_fill_off_the_axis_counts_where_every_histogram_is_told_to(
    counted: Any, one_by_one: bool
) -> None:
    assert statistics(filled(one_by_one))[:4] == [6.0, 14.0, 24.0, 270.0]


def test_a_histograms_own_flag_goes_before_the_one_for_them_all(counted: Any) -> None:
    histogram = Histogram.book("h", AXIS)
    histogram.set_stat_overflows(0)
    histogram.fill(9.0)
    assert not flow_counted(histogram) and statistics(histogram)[0] == 0.0
    count_flow(False)
    histogram.set_stat_overflows(1)
    histogram.fill(9.0)
    assert flow_counted(histogram) and statistics(histogram)[:3] == [1.0, 1.0, 9.0]


def test_sums_made_again_from_the_bins_take_the_flow_bins_unless_a_range_is_set(
    counted: Any,
) -> None:
    histogram = filled(True)
    reset_statistics(histogram)
    assert statistics(histogram)[:4] == [6.0, 14.0, 16.0, 65.5]
    assert histogram.entries == 6.0
    assert central_moment(histogram, 0, 3) == pytest.approx(-0.369182, rel=1e-5)
    histogram.axes[0].set_range(1, 3)
    assert statistics(histogram)[:4] == [2.0, 4.0, 3.0, 4.5]
    reset_statistics(histogram)
    assert histogram.entries == pytest.approx(36.0 / 14.0)


@pytest.mark.parametrize("one_by_one", [True, False])
def test_a_three_dimensional_profile_counts_flow_in_its_fills_but_never_from_its_bins(
    counted: Any, one_by_one: bool
) -> None:
    profile = Profile.book("p", AXIS, AXIS, AXIS)
    fills = [(1.0, 1.0, 1.0, 2.0, 1.0), (9.0, 1.0, 1.0, 3.0, 2.0)]
    if one_by_one:
        for x, y, z, t, w in fills:
            profile.fill(x, y, z, t, weight=w)
    else:
        *columns, weights = np.array(fills).T
        profile.fill(*columns, weight=weights)
    assert statistics(profile)[:4] == [3.0, 5.0, 19.0, 163.0]
    reset_statistics(profile)
    assert statistics(profile)[:4] == [1.0, 1.0, 1.5, 2.25]
