"""Standalone tests for pyhist histograms, profiles, sparse grids, efficiencies, and tests."""

from __future__ import annotations

import numpy as np
import pytest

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
    kolmogorov_test,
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
