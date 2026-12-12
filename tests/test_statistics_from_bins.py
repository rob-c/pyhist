"""What ROOT 6.40.04 makes of a histogram's bins: its moments, how its axes vary together, what
is between its bins, and the bins its axes have after their binning was changed.

The numbers are ROOT's on arm64, whose compiler fuses a multiply with the add that takes it, and
are exact with :data:`~pymaths.contraction.CONTRACTS` on. With it off, as on x86-64, the same sums
are each rounded twice and come out within a few units in the last place.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from pymaths import contraction

from pyhist import Histogram, moments

AXES = [(7, 0.1, 0.93), (5, -1.3, 2.6), (4, -5.0, 5.0)]


@pytest.fixture(params=[True, False], ids=["fused", "unfused"])
def rounded(request, monkeypatch):
    """ROOT's numbers to the bit where the compiler fuses, and within rounding where not."""
    monkeypatch.setattr(contraction, "CONTRACTS", request.param)
    return list if request.param else lambda numbers: pytest.approx(numbers, rel=1e-12, abs=1e-13)


def by_hand(ndim, errors=True):
    """A histogram whose bins were set, so nothing but the bins is left to make a mean from."""
    made = Histogram.book("h", *AXES[:ndim])
    strides = np.cumprod([1] + [axis[0] + 2 for axis in AXES[: ndim - 1]])
    cells = [
        int(np.dot(bins[::-1], strides))
        for bins in itertools.product(*[range(1, axis[0] + 1) for axis in AXES[:ndim]][::-1])
    ]
    made._core["fEntries"] = float(len(cells))  # SetBinContent counts one each
    made._cells()[cells] = [at * 37 % 101 / 7.0 for at in range(len(cells))]
    if errors:
        made._ensure_sumw2()[cells] = [(at * 23 % 31 / 9.0) ** 2 for at in range(len(cells))]
    return made


def described(made, ndim):
    """The mean and spread along each axis, the rest of the moments along the last, and from two
    axes up how the last varies with the first, with itself and with the one before it."""
    found = [made.mean(axis) for axis in range(ndim)] + [made.std(axis) for axis in range(ndim)]
    found += [made.skewness(ndim - 1), made.kurtosis(ndim - 1), made.effective_entries]
    if ndim > 1:
        found += [made.covariance(0, ndim - 1), made.covariance(ndim - 1, ndim - 1)]
        found.append(made.correlation(ndim - 2, ndim - 1))
    return found


WHOLE = {
    1: [
        0.5703623949579832, 0.1936755606976551, -0.13093277829754077, -1.448142571280873,
        51.32189745390392,
    ],
    2: [
        0.5309801633605601, 0.719171528588098, 0.23129201051788295, 1.0678546480402051,
        -0.04953709561426203, -1.2309770206042332, 473.42139335749914, -0.01200508894617397,
        1.1403135493410708, -0.04860630508686118,
    ],
    3: [
        0.5220821708583644, 0.6726828225231644, 0.04722024233784783, 0.23660971529393252,
        1.0868519679250168, 2.8107394033503095, -0.007962212727324428, -1.3748628940037968,
        1889.210497129947, 0.010335316491642765, 7.900255993546055, -0.018731541588254266,
    ],
}  # fmt: skip
RANGED = {
    1: [
        0.5465249433106576, 0.18099551609878875, -0.138440576323024, -1.5830625728528922, 48.0,
    ],
    2: [
        0.5148416936868205, 0.6125100133511348, 0.17324599118684444, 0.591185906407152,
        0.08010903059904632, -1.2560553606591593, 201.82132752992385, 0.024936807802990957,
        0.34950077593444584, 0.24347456121177666,
    ],
    3: [
        0.5068363254392667, 0.6651203208556151, -0.05681818181818186, 0.16462848753980852,
        0.6473508222958936, 1.2487080099906767, 0.09100315103865816, -1.991718426501035,
        466.70587478084474, -0.010470290905618438, 1.559271694214876, -0.08036896425800256,
    ],
}  # fmt: skip
#: ``Interpolate`` two, 31, 50, 77 and 99 hundredths of the way along every axis at once.
BETWEEN = {
    1: [0.0, 8.827142857142858, 1.4285714285714293, 11.418571428571429, 2.857142857142857],
    2: [0.0, 7.47192857142857, 3.285714285714287, 5.345499999999998, 6.571428571428571],
    3: [0.0, 5.569071428571425, 6.642857142857142, 9.078575714285712, 13.285714285714286],
}


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_moments_of_bins_set_by_hand_are_roots_with_a_range_and_without(rounded, ndim):
    made = by_hand(ndim)
    assert described(made, ndim) == rounded(WHOLE[ndim])
    for axis in made.axes:
        axis.set_range(2, axis.nbins - 1)
    assert described(made, ndim) == rounded(RANGED[ndim])


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_what_is_between_the_bins_is_worked_out_as_root_does(rounded, ndim):
    made = by_hand(ndim)
    found = []
    for part in (0.02, 0.31, 0.5, 0.77, 0.99):
        point = [low + (high - low) * part for _nbins, low, high in AXES[:ndim]]
        one = made.interpolate(point[0]) if ndim == 1 else moments.interpolate_grid(made, point)
        found.append(one)
    assert found == rounded(BETWEEN[ndim])


@pytest.mark.parametrize("point", [(-10.0, 0.0), (0.0, -10.0), (99.0, 3.0), (3.0, 99.0)])
def test_a_point_off_a_plane_is_taken_for_one_at_its_end(point):
    made = Histogram.book("h", (3, 0.0, 3.0), (3, 0.0, 3.0))
    made.fill([0.5, 2.5], [0.5, 2.5], weight=[7.0, 9.0])
    inside = [min(max(one, 0.0), 3.0) for one in point]
    found = moments.interpolate_grid(made, point)
    assert found == moments.interpolate_grid(made, inside) == (7.0 if -10.0 in point else 9.0)


#: ``GetBinError`` of the seven bins of ``ProjectionX("p", 2, 4[, 1, 3])``, and ``GetEntries``.
PROJECTED = {
    2: [
        2.494438257849294, 3.4372685107240044, 3.8070759331137367, 3.7761434373258727,
        2.3174059571793566, 3.2848323331321074, 3.646408684760431, 317.4222830971768,
    ],
    3: [
        4.023081553384816, 5.696002496878354, 6.321626607366412, 6.224206032960407,
        3.7218076054320504, 5.439907406619398, 6.905892992560148, 983.0498025611693,
    ],
}  # fmt: skip


@pytest.mark.parametrize("ndim", [2, 3])
def test_a_projections_errors_are_summed_square_by_square(rounded, ndim):
    summed = {"y": (2, 4)} if ndim == 2 else {"y": (2, 4), "z": (1, 3)}
    made = by_hand(ndim).projection("x", "p", summed)
    assert [*made.errors().tolist(), made.entries] == rounded(PROJECTED[ndim])


def test_an_integral_by_width_takes_each_bins_area_as_root_does(rounded):
    made = by_hand(2, errors=False)
    found = [made.integral(width=True), made.integral_error(width=True)]
    assert found == rounded([22.64578775510204, 1.447208297410326])
    assert made.integral() == pytest.approx(22.64578775510204 * 35 / (0.83 * 3.9))


def test_axes_with_nothing_in_them_or_no_spread_do_not_vary_together():
    empty = Histogram.book("h", *AXES[:2])
    assert (empty.covariance(), empty.correlation(), empty.correlation(1, 1)) == (0.0, 0.0, 1.0)
    empty.fill([0.5], [1.0])
    assert (empty.covariance(), empty.correlation()) == (0.0, 0.0)
    with pytest.raises(ValueError, match="axis=2 is not an axis"):
        empty.covariance(0, 2)


def test_a_spread_rounding_puts_below_zero_is_none():
    """ROOT 6.40 keeps ``x2 - x * x`` from going below zero where it took its magnitude."""
    made = Histogram.book("h", (24, 1e9, 1e9 + 86.4))
    made._moment_homes()["fTsumw"]["fTsumw"] = 1.0
    made._moment_homes()["fTsumwx"]["fTsumwx"] = 1e9 + 45.0
    made._moment_homes()["fTsumwx2"]["fTsumwx2"] = 1e18
    assert made.std() == 0.0


@pytest.mark.parametrize(
    ("asked", "kept"),
    [((3, 2), 0.0), ((3, -1), 2.0), ((2, 99), 3.0), ((-5, 2), 3.0), ((0, -1), 5.0)],
)
def test_a_last_bin_before_the_first_sums_nothing_unless_a_range_is_set(asked, kept):
    """ROOT's ``ProjectionX("p", 3, 2)`` is empty: a last bin below zero means all the rest of
    them, and one merely before the first means the range of the axis - if it has one."""
    made = Histogram.book("h", (4, 0.0, 4.0), (3, 0.0, 3.0))
    made.fill([0.5, 1.5, 2.5, 3.5, 3.5], [-1.0, 0.5, 1.5, 2.5, 9.0])
    found = made.projection_x("p", asked)
    assert found.values().sum() == found.entries == kept
    made.axes[1].set_range(2, 2)
    ranged = 1.0 if asked[1] < asked[0] else kept
    assert made.projection_x("p", asked).values().sum() == ranged


def test_a_profile_asked_for_no_bins_takes_the_range_or_nothing():
    made = Histogram.book("h", (4, 0.0, 4.0), (3, 0.0, 3.0))
    made.fill([0.5, 1.5, 2.5], [0.5, 1.5, 2.5])
    assert made.profile_x("p", (3, 2)).entries == 0.0
    assert made.profile_x("p").entries == 3.0
    made.axes[1].set_range(2, 3)
    assert [made.profile_x("p", asked).entries for asked in (None, (3, 2), (1, 1))] == [2, 2, 1]


def test_an_axis_given_new_ends_fills_and_reads_by_them_once_it_is_read_again():
    made = Histogram.book("h", (10, -4.0, 4.0))
    axis = made.axes[0]
    axis._row.update(fXmin=0.0, fXmax=16.0)
    axis.reread()
    made.fill([1.6, 15.9])
    assert made.values().tolist() == [0, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert (axis.low, axis.high) == (0.0, 16.0)


def test_a_bins_middle_and_width_are_the_ones_root_gives(monkeypatch):
    """``GetBinCenter`` of 10 bins from -4 to 4 is ``3.6000000000000005`` in the last, where the
    mean of its edges is 3.6."""
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    axis = Histogram.book("h", (10, -4.0, 4.0)).axes[0]
    assert axis.centers().tolist()[-1] == 3.6000000000000005
    assert axis.widths().tolist() == [0.8] * 10
    uneven = Histogram.book("h", [0.0, 1.0, 3.0]).axes[0]
    assert (uneven.centers().tolist(), uneven.widths().tolist()) == ([0.5, 2.0], [1.0, 2.0])
