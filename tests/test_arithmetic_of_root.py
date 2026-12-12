"""Adding, multiplying and dividing histograms to the last bit of ROOT 6.40.04's own.

``histogram_arithmetic.json`` is what a ROOT macro printed of two-bin histograms filled without
a random stream: for every operation each cell, flow and all, with its squared error, then the
entries, ``GetStats``, and whether the squares are kept - in hexadecimal, so nothing is lost.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pymaths.contraction import CONTRACTS, fmuladd

from pyhist import Histogram, Profile
from pyhist.moments import statistics

ROOTS = json.loads((Path(__file__).parent / "histogram_arithmetic.json").read_text())
#: ROOT's numbers are to the last bit where the compiler fused as it did for them.
REL = 0.0 if CONTRACTS else 1e-12


@pytest.fixture
def held() -> dict[str, Histogram]:
    """The macro's histograms: what passed, all that was tried, its counts, and floats."""
    made = {name: Histogram.book(name, (2, 0.0, 2.0)) for name in "abc"}
    made["g"] = Histogram.book("g", (2, 0.0, 2.0), kind="F")
    for name in "abg":
        made[name].sumw2()
    for i in range(60):
        x = fmuladd(1.6, math.sin(0.37 * i), 1.0)  # as the macro was compiled
        w = fmuladd(0.9, abs(math.cos(0.71 * i)), 0.1)
        made["b"].fill(x, weight=w)
        made["c"].fill(x)
        made["g"].fill(x, weight=1.1 * w)
        if i % 3:
            made["a"].fill(x, weight=w)
    return made


def said(h: Histogram) -> list[float]:
    cells = np.column_stack([h.values(flow=True), h.variances(flow=True)]).ravel()
    kept = len(h._core["fSumw2"]) > 0
    return [*map(float, cells), h.entries, *statistics(h)[:4], float(kept)]


#: Each operation: which histogram it is done to, and how.
DONE = {
    "add": ("a", lambda t, h: t.add(h["b"], 0.37)),
    "subtract": ("a", lambda t, h: t.add(h["b"], -0.37)),
    "plain": ("c", lambda t, h: t.add(h["c"])),
    "counts scaled": ("c", lambda t, h: t.add(h["c"], 0.5)),
    "sum": ("c", lambda t, h: t.become_sum(h["a"], h["b"], 0.3, 0.7)),
    "float sum": ("g", lambda t, h: t.become_sum(h["g"], h["b"], 0.3, 0.7)),
    "sum with itself": ("a", lambda t, h: t.become_sum(t, h["b"], 2, 0.5)),
    "difference": ("a", lambda t, h: t.become_sum(h["a"], h["b"], 1, -1)),
    "sum of counts": ("c", lambda t, h: t.become_sum(h["c"], h["c"])),
    "multiply": ("a", lambda t, h: t.multiply(h["b"])),
    "product": ("c", lambda t, h: t.become_product(h["a"], h["b"], 0.3, 0.7)),
    "divide": ("a", lambda t, h: t.divide(h["b"])),
    "ratio": ("c", lambda t, h: t.become_ratio(h["a"], h["b"], 0.3, 0.7)),
    "efficiency": ("c", lambda t, h: t.become_ratio(h["a"], h["b"], 0.3, 0.7, binomial=True)),
}


def root(name: str) -> list[float]:
    return [float.fromhex(word) for word in ROOTS[name].split()]


@pytest.mark.parametrize("name", list("abcg"))
def test_the_histograms_start_as_root_s_do(held, name) -> None:
    assert said(held[name]) == pytest.approx(root(name), rel=REL, abs=0)


@pytest.mark.parametrize("name", list(DONE))
def test_an_operation_leaves_root_s_bins_errors_sums_and_entries(held, name) -> None:
    start, operation = DONE[name]
    done = held[start].copy()
    operation(done, held)
    assert said(done) == pytest.approx(root(name), rel=REL, abs=0 if CONTRACTS else 1e-12)


def test_an_efficiency_in_place_is_the_one_made_of_two(held) -> None:
    passed = held["a"].copy()
    passed.divide(held["b"], binomial=True)
    other = held["c"].copy()
    other.become_ratio(held["a"], held["b"], binomial=True)
    assert said(passed) == said(other)
    assert passed.entries == held["b"].entries


def test_an_addition_with_nothing_in_it_leaves_the_entries_alone() -> None:
    empty, other = Histogram.book("e", (2, 0.0, 2.0)), Histogram.book("o", (2, 0.0, 2.0))
    empty.add(other, 0.5)
    assert empty.entries == 0.0


def test_a_histogram_given_a_normalisation_is_added_at_it() -> None:
    held, other = Histogram.book("h", (2, 0.0, 2.0)), Histogram.book("o", (2, 0.0, 2.0))
    other.fill([0.5, 0.5, 0.5, 1.5])
    other._core["fNormFactor"] = 2.0
    held.sumw2()
    held.add(other)
    assert held.values().tolist() == [1.5, 0.5]
    assert held.variances().tolist() == [0.75, 0.25]


def test_a_histogram_whose_squares_come_to_nothing_resets_to_its_total() -> None:
    held = Histogram.book("h", (2, 0.0, 2.0))
    held.fill([0.5, 1.5])
    held.sumw2()
    held._core["fSumw2"][:] = 0.0
    held.add(held.copy(), -0.5)
    assert held.entries == 1.0


def test_counts_multiplied_or_divided_still_keep_no_squares(held) -> None:
    counts = held["c"]
    product, ratio = counts.copy(), counts.copy()
    product.become_product(counts, counts)
    ratio.become_ratio(counts, counts)
    assert ratio.values().tolist() == [1.0, 1.0]
    assert product.values().tolist() == (counts.values() ** 2).tolist()
    assert len(product._core["fSumw2"]) == len(ratio._core["fSumw2"]) == 0


def test_a_profile_becomes_the_sum_of_two_even_if_it_is_one_of_them() -> None:
    one, other = Profile.book("p", (2, 0.0, 2.0)), Profile.book("q", (2, 0.0, 2.0))
    one.fill([0.5, 1.5], [1.0, 2.0])
    other.fill([0.5, 1.5], [3.0, 6.0])
    one.become_sum(one, other, 1, 2)
    assert one.values().tolist() == pytest.approx([7 / 3, 14 / 3])
    assert one.entries == 6
