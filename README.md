# pyhist

Pure-Python, NumPy-backed scientific histogramming, profiles, sparse N-D histograms, irregular 2-D
polygonal bins, binomial efficiencies, and statistical comparison tests — extracted from
[xrdroot](https://github.com/rob-c/xrdroot) with zero CERN ROOT dependency.

## Features

- **1-D, 2-D, 3-D and N-D histograms** (`Histogram`, `NDHistogram`) with underflow/overflow bins,
  weighted `Sumw2` variance tracking, compensated Kahan/FMA moments, rebinning, slicing/projection,
  and UHI compatibility.
- **Profile histograms** (`Profile` 1-D/2-D/3-D) with spread, error-on-mean, and weighted error options.
- **Sparse & polygonal histograms** (`SparseHistogram` for high-dimensional sparse data,
  `PolyHistogram` for arbitrary 2-D polygon bins).
- **Binomial efficiencies** (`Efficiency`) with Clopper-Pearson, Wilson, Feldman-Cousins, Agresti-Coull,
  Mid-P, Normal, and Bayesian credible intervals.
- **Statistical comparison tests**: chi-square (`chi2_test`), Kolmogorov-Smirnov (`kolmogorov_test`),
  and Anderson-Darling (`anderson_darling_test`).

## Quick Start

```python
import numpy as np
from pyhist import Histogram, Profile, Efficiency, chi2_test

h = Histogram.book("gauss", (60, -3.0, 3.0))
h.fill(np.random.default_rng(0).normal(0.0, 1.0, 10_000))
print(h.mean(), h.std(), h.entries)
```
