"""Pure-Python, NumPy-backed scientific histograms, profiles, sparse grids and efficiencies.

Provides 1-D, 2-D, 3-D and N-D weighted histograms (UHI-compliant), profile histograms,
sparse N-D histograms, irregular 2-D polygonal bins, exact binomial confidence intervals
(Clopper-Pearson, Wilson, Feldman-Cousins, Bayesian), chi-square and Kolmogorov-Smirnov
comparison tests, and compensated Kahan/FMA moments with no CERN ROOT dependency.
"""

from __future__ import annotations

from .booking import Binning, binning, split_title
from .compare import Chi2Result, chi2_test, chi2_test_full, kolmogorov_test
from .display import Displayed, use_display_hooks
from .distribution import cumulative, quantiles, smooth
from .efficiency import Efficiency, beta_quantile, regularized_beta
from .errors import FormatError, HistError, UnsupportedFeatureError, use_error_types
from .hist import Axis, Histogram, Traits
from .ndhist import DenseHistogram, NDHistogram
from .polybins import PolyBins, inside
from .profile import Profile
from .slicing import Locator, loc, overflow, rebin, underflow
from .sparse import SparseHistogram

__all__ = [
    "Axis",
    "Binning",
    "Chi2Result",
    "DenseHistogram",
    "Displayed",
    "Efficiency",
    "FormatError",
    "HistError",
    "Histogram",
    "Locator",
    "NDHistogram",
    "PolyBins",
    "Profile",
    "SparseHistogram",
    "Traits",
    "UnsupportedFeatureError",
    "beta_quantile",
    "binning",
    "chi2_test",
    "chi2_test_full",
    "cumulative",
    "inside",
    "kolmogorov_test",
    "loc",
    "overflow",
    "quantiles",
    "rebin",
    "regularized_beta",
    "smooth",
    "split_title",
    "underflow",
    "use_display_hooks",
    "use_error_types",
]
