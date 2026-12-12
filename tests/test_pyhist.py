"""Standalone tests for pyhist histograms, profiles, sparse grids, efficiencies, and tests."""

from __future__ import annotations

import numpy as np
import pytest
from pymaths import contraction

import pyhist
from pyhist import (
    DenseHistogram,
    Efficiency,
    FormatError,
    Histogram,
    PolyBins,
    Profile,
    SparseHistogram,
    chi2_test,
    filling,
    kolmogorov_test,
    ndhist,
    use_error_types,
)


def test_1d_and_2d_histogram_fill_moments_rebin_and_projection() -> None:
    rng = np.random.default_rng(42)
    h = Histogram.book("h1", (80, -4.0, 4.0))
    samples = rng.normal(0.5, 1.2, 5000)
    h.fill(samples)
    assert h.entries == pytest.approx(5000.0)
    assert h.mean() == pytest.approx(float(samples.mean()), abs=0.08)
    assert h.std() == pytest.approx(float(samples.std()), abs=0.08)
    assert h.rebin(2).axes[0].nbins == 40

    h2 = Histogram.book("h2", (40, -4.0, 4.0), (40, -4.0, 4.0))
    h2.fill(rng.normal(0.0, 1.0, 1000), rng.normal(0.0, 1.0, 1000))
    proj = h2.projection_x()
    assert proj.values().sum() == pytest.approx(h2.values().sum())


def test_a_title_names_the_axes_a_histogram_is_not_binned_along_too() -> None:
    """ROOT 6.40.04: ``TH1D("h", "one;x;y", 5, 0, 10)`` has a y axis titled ``y`` - where the
    label of what it counts goes - and a ``TH2D`` of ``"two;x;y;z"`` a z axis titled ``z``."""
    one = Histogram.book("h", (5, 0.0, 10.0), title="one;x;y")
    assert one.title == "one"
    assert [one._core[f"f{letter}axis"]["TNamed"]["fTitle"] for letter in "XYZ"] == ["x", "y", ""]
    two = Histogram.book("h", (5, 0.0, 10.0), (5, 0.0, 10.0), title="two;x;y;z")
    assert [two._core[f"f{letter}axis"]["TNamed"]["fTitle"] for letter in "XYZ"] == ["x", "y", "z"]
    profile = Profile.book("p", (5, 0.0, 10.0), title="prof;x;mean of y")
    assert profile._core["fYaxis"]["TNamed"]["fTitle"] == "mean of y"
    assert [axis.title for axis in one.axes] == ["x"]


def test_a_profile_says_the_range_of_what_it_averages() -> None:
    ranged = Profile.book("p", (5, 0.0, 10.0), value_range=(0.5, 3.0), error_option="s")
    assert (ranged.value_range(), ranged.error_mode) == ((0.5, 3.0), "s")
    assert Profile.book("q", (5, 0.0, 10.0)).value_range() == (0.0, 0.0)
    flat = Profile.book("r", (5, 0.0, 10.0), (4, 0.0, 8.0), value_range=(1.0, 9.0))
    assert flat.value_range() == (1.0, 9.0)


def test_a_semicolon_written_with_a_hash_stays_in_the_title_it_is_in() -> None:
    """ROOT 6.40.04: ``TH1D("h", "a #; b;x #; y", 5, 0, 10)`` is titled ``a ; b``, its x axis
    ``x ; y``."""
    made = Histogram.book("h", (5, 0.0, 10.0), title="a #; b;x #; y")
    assert (made.title, made.axes[0].title) == ("a ; b", "x ; y")


def test_a_fourth_title_after_the_axes_three_is_dropped() -> None:
    """ROOT 6.40.04: ``TH1D("g", "t;x;y;z;w", 5, 0, 10)`` has a z axis titled ``z``."""
    made = Histogram.book("g", (5, 0.0, 10.0), title="t;x;y;z;w")
    assert [made._core[f"f{letter}axis"]["TNamed"]["fTitle"] for letter in "XYZ"] == ["x", "y", "z"]


def test_profile_sparse_dense_poly_and_efficiency() -> None:
    prof = Profile.book("p", (10, 0.0, 10.0))
    xs = np.linspace(0.5, 9.5, 100)
    prof.fill(xs, 2.0 * xs + 1.0)
    assert prof.values()[5] == pytest.approx(12.0, abs=0.6)

    axis_row = pyhist.booking.axis_members("x", 10, 0.0, 10.0, np.empty(0, dtype=np.float64))
    sp = SparseHistogram.booked("TArrayD", {"fName": "sp", "fTitle": "sparse"}, [axis_row] * 3)
    sp.fill((1.5, 2.5, 3.5))
    sp.fill((1.5, 2.5, 3.5))
    assert sp.count() == 1
    assert sp.integral(False) == pytest.approx(2.0)

    nd = DenseHistogram.booked("TArrayD", {"fName": "nd", "fTitle": "dense"}, [axis_row] * 4)
    nd.fill((1.5, 2.5, 3.5, 4.5))
    assert nd.integral(False) == pytest.approx(1.0)

    poly = PolyBins()
    poly.add([([0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0])])
    assert poly.find(1.0, 1.0) == 1

    passed = Histogram.book("pass", (2, 0.0, 2.0))
    total = Histogram.book("tot", (2, 0.0, 2.0))
    passed.fill(np.array([0.5] * 8 + [1.5] * 2))
    total.fill(np.array([0.5] * 10 + [1.5] * 10))
    eff = Efficiency.from_histograms(passed, total)
    assert eff.values()[0] == pytest.approx(0.8)
    assert eff.values()[1] == pytest.approx(0.2)


def test_statistical_comparison_and_error_seam() -> None:
    edges = np.linspace(0.0, 10.0, 11)
    h1 = Histogram.new("a", edges, np.full(10, 50.0))
    h2 = Histogram.new("b", edges, np.full(10, 50.0))
    assert chi2_test(h1, h2, "UU") == pytest.approx(1.0)
    assert kolmogorov_test(h1, h2, "") == pytest.approx(1.0)

    class _HostFormat(ValueError):
        pass

    use_error_types(format_error_type=_HostFormat)
    try:
        with pytest.raises(_HostFormat):
            raise pyhist.errors.format_error("bad")
    finally:
        use_error_types(format_error_type=FormatError)


#: ROOT 6.40.04's centres of seven bins from 0.1 to 0.93, on a machine that fuses and one that
#: does not: the third, the seventh and the one past the end differ in their last bit.
CENTRES = [0.04071428571428572, 0.1592857142857143, None, 0.39642857142857146, 0.515]
CENTRES += [0.6335714285714286, None, 0.8707142857142858, None]
FUSED = {2: 0.27785714285714286, 6: 0.7521428571428572, 8: 0.9892857142857143}
APART = {2: 0.2778571428571429, 6: 0.7521428571428571, 8: 0.9892857142857143}


@pytest.mark.parametrize(("fuses", "last_bits"), [(True, FUSED), (False, APART)])
def test_centres_are_rounded_once_where_the_machine_fuses(monkeypatch, fuses, last_bits):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    expected = [last_bits.get(i, centre) for i, centre in enumerate(CENTRES)]
    assert pyhist.Histogram.book("h", (7, 0.1, 0.93)).axes[0].root_centers().tolist() == expected


def test_the_ends_of_an_even_axis_are_the_ends_it_was_given():
    edges = pyhist.Histogram.book("h", (7, 0.1, 0.93)).axes[0].edges()
    assert (edges[0], edges[-1]) == (0.1, 0.93)
    assert np.diff(edges) == pytest.approx(0.83 / 7)


@pytest.mark.parametrize("fuses", [True, False])
@pytest.mark.parametrize("nbins", [3, 4, 7, 50, 100])
def test_edges_given_are_the_edges_kept_whether_the_machine_fuses_or_not(
    monkeypatch, fuses, nbins
):
    # NumPy multiplies and adds in two roundings, so on a machine that fuses its even edges may
    # be a bit away from ROOT's: the axis must then keep them, not say them from its two ends.
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    given = np.histogram(np.random.default_rng(nbins).normal(size=50), bins=nbins)
    assert Histogram.of(given).edges().tolist() == given[1].tolist()


@pytest.mark.parametrize("fuses", [True, False])
def test_roots_own_even_edges_are_kept_as_a_count_and_two_ends(monkeypatch, fuses):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    booked = Histogram.book("h", (50, -5.0, 5.0)).axes[0]
    made = Histogram.new("copy", booked.edges(), np.ones(50)).axes[0]
    assert booked.even and made.even and made.edges()[-1] == 5.0


#: Where ROOT 6.40.04's 50 bins from -5 to 5 end when the end is worked out from the bins, on a
#: machine that fuses and on one that does not; the axis' own limit is 5 on both.
WORKED_OUT = {True: 5.000000000000001, False: 5.0}


@pytest.mark.parametrize("fuses", [True, False])
def test_a_projection_ends_where_its_last_bin_does_unless_the_axis_is_kept(monkeypatch, fuses):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    axis = (50, -5.0, 5.0)
    flat, deep = Histogram.book("h2", axis, axis), Histogram.book("h3", axis, axis, axis)
    made = [flat.projection("x"), flat.profile_x(), deep.projection("z"), deep.projection("xy")]
    assert [one.axes[0].high for one in made] == [WORKED_OUT[fuses]] * 4
    assert flat.projection("x", original=True).axes[0].high == 5.0


@pytest.mark.parametrize("fuses", [True, False])
def test_quantiles_and_many_dimensional_axes_have_the_edges_worked_out(monkeypatch, fuses):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    made = Histogram.book("h", (60, -5.0, 5.0))
    made.fill([4.75])  # the last bin but one, whose end is where the distribution reaches one
    assert made.quantiles([1.0])[0] == (4.833333333333333 if fuses else 4.833333333333332)
    row = ndhist.booked_axis(0, 50, -5.0, 5.0)
    assert ndhist.up_edge(row, 50) == WORKED_OUT[fuses]
    assert ndhist.low_edge(row, 1) == -5.0


#: ``FindBin`` in ROOT 6.40.04, arm64, of each edge of an axis read from six decimals: the
#: edges that are the double below the axis' own are the ones found a bin lower.
FOUND = {
    (50, -5.0, 5.0): (
        "1 2 3 4 5 6 7 8 9 9 11 12 12 14 14 15 16 17 19 19 20 21 22 23 24 25 26 27 28 29 30 31 32 "
        "33 34 35 37 37 38 39 40 41 42 43 44 45 47 48 48 49 51"
    ),
    (30, -5.0, 5.0): (
        "1 1 3 4 4 6 7 7 9 10 10 12 13 13 15 16 16 18 19 19 21 22 22 24 25 25 27 28 28 30 31"
    ),
    (7, 0.1, 0.93): "1 1 3 3 5 5 7 8",
    (13, -1.3, 2.6): "1 2 3 3 4 5 6 7 8 9 10 11 12 14",
}


def edges_to_six_places(nbins, low, high):
    return [round(low + at * (high - low) / nbins, 6) for at in range(nbins + 1)]


@pytest.mark.parametrize("axis", FOUND)
def test_a_value_on_an_edge_goes_to_the_bin_root_puts_it_in(monkeypatch, axis):
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    values, expected = edges_to_six_places(*axis), [int(bin) for bin in FOUND[axis].split()]
    held = Histogram.book("h", axis).axes[0]
    assert held.find_bin(values).tolist() == expected
    assert [filling.one_bin(held, value) for value in values] == expected
    row = ndhist.booked_axis(0, *axis)
    assert [ndhist.find_bin(row, value) for value in values] == expected


#: Axes fine and coarse: the last two have bins about as wide as the rounding of their edges.
AXES = [
    (50, -5.0, 5.0), (3, -1e-3, 1e-3), (1000, 0.0, 10.0), (24, 1e9, 1e9 + 86.4),
    (4, 1e9, 1e9 + 1e-6), (9, 1e15, 1e15 + 2.0),
]  # fmt: skip


@pytest.mark.parametrize("fuses", [True, False])
@pytest.mark.parametrize("axis", AXES)
def test_every_way_to_find_a_bin_follows_roots_rule_beside_every_edge(monkeypatch, fuses, axis):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    nbins, low, high = axis
    width = (high - low) / nbins
    edges = low + width * np.arange(nbins + 1.0)
    values = np.concatenate([edges, np.nextafter(edges, low), np.nextafter(edges, high)])
    values = values[(values >= low) & (values < high)]
    near = ((values - low) / width).astype(int)
    below = contraction.fmuladd(near + 0.0, width, low)
    above = contraction.fmuladd(near + 1.0, width, low)
    expected = (1 + near - (values < below) + (above <= values)).tolist()
    held = Histogram.book("h", axis).axes[0]
    assert held.find_bin(values).tolist() == expected
    assert [int(held.find_bin(value)) for value in values] == expected
    assert [filling.one_bin(held, value) for value in values.tolist()] == expected


def test_values_off_the_axis_and_on_it_are_told_apart_whether_filled_together_or_not():
    values = np.array([-6.0, -5.0, 4.9, 5.0, np.inf, -np.inf, np.nan, 0.05])
    together, apart = (Histogram.book("h", (50, -5.0, 5.0)) for _ in range(2))
    together.fill(values)
    for value in values.tolist():
        filling.fill_one(apart, (value,), 1.0)
    assert together.values(flow=True).tolist() == apart.values(flow=True).tolist()
    assert together.axes[0].find_bin(values).tolist()[:7] == [0, 1, 50, 51, 51, 0, 51]
    assert together.mean() == apart.mean() and together.std() == apart.std()
