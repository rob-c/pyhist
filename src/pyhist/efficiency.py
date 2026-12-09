"""Efficiencies: how often something passed, with an interval that stays in [0, 1].

A ``TEfficiency`` in a file is two histograms - what passed, and everything
that was tried - and the few settings that say how the fraction's
uncertainty is to be worked out. The efficiency itself and its interval are
not stored anywhere; ROOT works them out when asked, and so does this, the
same way and with the same defaults read out of the object.

Dividing the two histograms and propagating their errors is the one way not
to do it: an event in the numerator is also in the denominator, and the
interval that pretends otherwise runs past one and has no width at zero.
Every method here is one of ROOT's, and no interval it works out can leave
[0, 1] - the posterior *mode* is ROOT's own quotient, clipped, so it sits on
an end whenever ROOT's does.

The Beta quantile the exact and Bayesian intervals need is worked out here,
by a continued fraction and a guarded Newton step, rather than by SciPy,
which is not a dependency: it agrees with SciPy's ``betaincinv`` to better
than one part in 10^12 over the ranges an efficiency is ever computed at.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from pymaths import beta_quantile, regularized_beta

from . import errors as _errors
from .arithmetic import compatible
from .booking import FILL, LINE, MARKER, split_title
from .display import Displayed
from .filling import arrays, fill_histogram
from .moments import statistics as get_stats

if TYPE_CHECKING:
    from .hist import Histogram

__all__ = ["EFFICIENCIES", "METHODS", "Efficiency", "beta_quantile", "regularized_beta"]

#: The class this reads.
EFFICIENCIES = ("TEfficiency",)

#: ROOT's ``EStatOption``, by the number ``fStatisticOption`` holds.
METHODS = {
    0: "clopper-pearson",
    1: "normal",
    2: "wilson",
    3: "agresti-coull",
    4: "feldman-cousins",
    5: "jeffreys",
    6: "uniform",
    7: "bayesian",
    8: "mid-p",
}

#: The methods whose interval is a Beta posterior's, and so whose prior counts.
BAYESIAN = ("jeffreys", "uniform", "bayesian")

#: The bits of ``fBits`` a ``TEfficiency`` keeps its own settings in: quote
#: the posterior's mode rather than its mean, take the shortest interval
#: rather than the central one, give each bin a prior of its own, and weight
#: the fills.
POSTERIOR_MODE = 1 << 15
SHORTEST_INTERVAL = 1 << 16
BIN_PRIOR = 1 << 17
USE_WEIGHTS = 1 << 18


def _normal_quantile(p: float) -> float:
    import statistics

    return statistics.NormalDist().inv_cdf(p)


def _clopper_pearson(passed: float, total: float, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    low = 0.0 if passed == 0 else beta_quantile(tail, passed, total - passed + 1.0)
    high = 1.0 if passed == total else beta_quantile(1.0 - tail, passed + 1.0, total - passed)
    return low, high


def _clipped(centre: float, half: float) -> tuple[float, float]:
    return max(centre - half, 0.0), min(centre + half, 1.0)


def _normal(passed: float, total: float, level: float) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    average = passed / total
    kappa = _normal_quantile((1.0 + level) / 2.0)
    return _clipped(average, kappa * math.sqrt(average * (1.0 - average) / total))


def _wilson(passed: float, total: float, level: float) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    average = passed / total
    kappa = _normal_quantile((1.0 + level) / 2.0)
    squared = kappa * kappa
    centre = (passed + squared / 2.0) / (total + squared)
    root = math.sqrt(total * average * (1.0 - average) + squared / 4.0)
    return _clipped(centre, kappa / (total + squared) * root)


def _agresti_coull(passed: float, total: float, level: float) -> tuple[float, float]:
    kappa = _normal_quantile((1.0 + level) / 2.0)
    squared = kappa * kappa
    centre = (passed + squared / 2.0) / (total + squared)
    return _clipped(centre, kappa * math.sqrt(centre * (1.0 - centre) / (total + squared)))


#: The frequentist intervals, each of one bin's passed and total at a level.
FREQUENTIST = {
    "clopper-pearson": _clopper_pearson,
    "normal": _normal,
    "wilson": _wilson,
    "agresti-coull": _agresti_coull,
}


def _central(a: float, b: float, level: float) -> tuple[float, float]:
    """The central interval of a Beta(a, b) posterior, as ROOT's ``BetaCentralInterval``."""
    if a <= 0.0 or b <= 0.0:
        return 0.0, 1.0
    return beta_quantile((1.0 - level) / 2.0, a, b), beta_quantile((1.0 + level) / 2.0, a, b)


#: What a freshly made ``TEfficiency`` holds beside its histograms, as ROOT
#: makes one: a flat Beta prior, ``kDefConfLevel`` - one Gaussian sigma, to
#: the digits ROOT writes it with - Clopper-Pearson, a weight of one, and a
#: fill colour of its own.
DEFAULTS = {
    "fBeta_alpha": 1.0,
    "fBeta_beta": 1.0,
    "fConfLevel": 0.682689492137,
    "fStatisticOption": 0,
    "fWeight": 1.0,
}
EFFICIENCY_FILL = {**FILL, "fFillColor": 19}

#: The bits every freshly made object carries: on the heap, and not deleted.
FRESH = 0x03000000


def _suffixed(title: str, suffix: str) -> str:
    """A title with ``suffix`` after its first part, before any axis titles."""
    head, semicolon, rest = str(title).partition(";")
    return head + suffix + semicolon + rest


def _members(
    name: str, title: str, passed: Histogram, total: Histogram, bits: int
) -> dict[str, Any]:
    """Every member of a ``TEfficiency`` holding ``passed`` and ``total``."""
    return {
        "TNamed": {"fName": str(name), "fTitle": str(title), "fBits": FRESH | bits},
        "TAttLine": dict(LINE),
        "TAttFill": dict(EFFICIENCY_FILL),
        "TAttMarker": dict(MARKER),
        **DEFAULTS,
        "fBeta_bin_params": [],
        "fFunctions": [],
        "fPassedHistogram": passed,
        "fTotalHistogram": total,
    }


def _same(one: float, other: float, tolerance: float) -> bool:
    """``TMath::AreEqualRel``: equal to within a fraction of their size."""
    return abs(one - other) <= 0.5 * tolerance * (abs(one) + abs(other))


def _posterior_mode(a: Any, b: Any) -> Any:
    """The mode of a Beta(a, b) posterior, held in [0, 1] as ROOT's ``TEfficiency`` holds it.

    ROOT quotes ``(a - 1) / (a + b - 2)`` and clips the answer to the unit interval, which the
    6.40 oracle states in three shapes: a Beta(0.5, 5.5) asks for -0.125 and answers 0, a
    Beta(4.5, 0.5) asks for 1.17 and answers 1, and a Beta(1, 1) - where the quotient is 0/0 -
    answers the mean, 0.5.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        mode = (a - 1.0) / (a + b - 2.0)
    # a zero spread is a signed infinity, or 0/0 for Beta(1, 1), whose mode is its mean
    centred = np.where(np.isnan(mode), a / (a + b), mode)
    return np.clip(centred, 0.0, 1.0)


def _filled_with_weights(passed: Histogram, total: Histogram) -> bool:
    """``TEfficiency::CheckWeights``: whether the sums of weights are not simply counts."""
    if passed._sumw2() is None and total._sumw2() is None:
        return False
    tolerance = 1e-5 if total.classname == "TH1F" else 1e-12
    return not all(
        _same(found[0], found[1], tolerance) for found in (get_stats(passed), get_stats(total))
    )


class Efficiency(Displayed):
    """A ``TEfficiency``: what passed, out of what was tried, bin by bin.

        >>> eff = f["trigger"]                               # doctest: +SKIP
        >>> eff.values(), eff.intervals()
        >>> eff.intervals(level=0.95, method="wilson")

    :attr:`passed` and :attr:`total` are the two histograms it was filled
    into; :meth:`values` is the efficiency in each bin and :meth:`intervals`
    the low and high end of the confidence interval on it, by the method and
    at the level the object was saved with unless asked for another. Bins
    are indexed as a :class:`~.hist.Histogram`'s are, and ``flow=True``
    brings back the two at each end.
    """

    __slots__ = ("classname", "members", "passed", "total")

    def __init__(self, classname: str, members: dict[str, Any]) -> None:
        from .hist import Histogram

        passed, total = members.get("fPassedHistogram"), members.get("fTotalHistogram")
        if not isinstance(passed, Histogram) or not isinstance(total, Histogram):
            raise _errors.format_error(f"a {classname} was written without its two histograms")
        #: The class the file says this is.
        self.classname = classname
        #: Every member, as it was written.
        self.members = members
        #: What passed, and what was tried: the two histograms it was filled into.
        self.passed: Histogram = passed
        self.total: Histogram = total

    def __repr__(self) -> str:
        shape = " x ".join(str(count) for count in self.total.shape)
        return f"<{self.classname} {self.name!r} of {shape} bins, by {self.method}>"

    @property
    def name(self) -> str:
        return str(self.members["TNamed"]["fName"])

    @property
    def title(self) -> str:
        return str(self.members["TNamed"]["fTitle"])

    @property
    def axes(self) -> tuple[Any, ...]:
        """The axes of the histograms, which are the same two sets of axes."""
        return self.total.axes

    @property
    def method(self) -> str:
        """How the interval is worked out unless asked otherwise: ``fStatisticOption``."""
        return METHODS.get(int(self.members.get("fStatisticOption", 0)), "clopper-pearson")

    @property
    def level(self) -> float:
        """The confidence level the interval is quoted at: ``fConfLevel``."""
        return float(self.members.get("fConfLevel", 0.682689492137086))

    @property
    def _bits(self) -> int:
        return int(self.members["TNamed"].get("fBits", 0))

    def _counts(self, flow: bool) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        if self._bits & USE_WEIGHTS:
            raise _errors.unsupported_error(
                f"{self.name!r} was filled with weights, whose intervals ROOT works out by "
                f"a normal approximation over the weighted sums that this reader does not "
                f"reproduce; passed and total are here to work from"
            )
        return (
            np.asarray(self.passed.values(flow), dtype=np.float64),
            np.asarray(self.total.values(flow), dtype=np.float64),
        )

    def _chosen(self, method: str | None) -> str:
        chosen = self.method if method is None else method.lower()
        if chosen in ("feldman-cousins", "mid-p"):
            raise _errors.unsupported_error(
                f"{chosen} intervals are not worked out by this reader; clopper-pearson, "
                f"normal, wilson, agresti-coull, jeffreys, uniform and bayesian are"
            )
        if chosen not in METHODS.values():
            raise ValueError(f"method={method!r} is not one of {', '.join(METHODS.values())}")
        return chosen

    def _priors(self, method: str, shape: tuple[int, ...], flow: bool) -> tuple[Any, Any]:
        """The Beta prior of every bin, which a Bayesian interval is built on."""
        if method == "jeffreys":
            return np.full(shape, 0.5), np.full(shape, 0.5)
        if method == "uniform":
            return np.ones(shape), np.ones(shape)
        alpha = float(self.members.get("fBeta_alpha", 1.0))
        beta = float(self.members.get("fBeta_beta", 1.0))
        cells = [len(axis) + 2 for axis in self.axes]
        flat_alpha = np.full(int(np.prod(cells)), alpha)
        flat_beta = np.full(int(np.prod(cells)), beta)
        if self._bits & BIN_PRIOR:
            for index, pair in enumerate(self.members.get("fBeta_bin_params", ())):
                flat_alpha[index], flat_beta[index] = pair
        return self.total._shaped(flat_alpha, flow), self.total._shaped(flat_beta, flow)

    def values(self, flow: bool = False, method: str | None = None) -> np.ndarray[Any, Any]:
        """The efficiency in each bin, as ``TEfficiency::GetEfficiency`` gives it.

        ``passed / total``, and zero where nothing was tried; for a Bayesian
        method the mean of the posterior instead - or its mode, if the object
        was told to quote that, which ROOT clips to the unit interval - so an
        empty bin is not zero.
        """
        chosen = self._chosen(method)
        passed, total = self._counts(flow)
        if chosen not in BAYESIAN:
            return np.divide(passed, total, out=np.zeros_like(passed), where=total != 0)
        alpha, beta = self._priors(chosen, passed.shape, flow)
        a, b = passed + alpha, total - passed + beta
        if self._bits & POSTERIOR_MODE:
            return _posterior_mode(a, b)
        return a / (a + b)

    def intervals(
        self, level: float | None = None, method: str | None = None, flow: bool = False
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The low and high end of the confidence interval in every bin.

            >>> low, high = eff.intervals(level=0.95, method="jeffreys")  # doctest: +SKIP

        ``level`` is ``fConfLevel`` and ``method`` ``fStatisticOption`` unless
        given: ``clopper-pearson`` (ROOT's default, and exact), ``normal``,
        ``wilson``, ``agresti-coull``, and the Bayesian ``jeffreys``,
        ``uniform`` and ``bayesian`` - the last with the prior the object was
        saved with. Each is ROOT's own formula, so the numbers are the ones
        ``GetEfficiencyErrorLow`` and ``GetEfficiencyErrorUp`` are made from.
        """
        chosen = self._chosen(method)
        level = self.level if level is None else float(level)
        if not 0.0 < level < 1.0:
            raise ValueError(f"a confidence level is between 0 and 1, not {level}")
        passed, total = self._counts(flow)
        if chosen in FREQUENTIST:
            one = FREQUENTIST[chosen]
            pairs = [one(p, t, level) for p, t in zip(passed.ravel(), total.ravel(), strict=False)]
        else:
            pairs = self._bayesian(chosen, passed, total, level, flow)
        low = np.array([pair[0] for pair in pairs], dtype=np.float64).reshape(passed.shape)
        high = np.array([pair[1] for pair in pairs], dtype=np.float64).reshape(passed.shape)
        return low, high

    def _bayesian(
        self,
        method: str,
        passed: np.ndarray[Any, Any],
        total: np.ndarray[Any, Any],
        level: float,
        flow: bool,
    ) -> list[tuple[float, float]]:
        if self._bits & SHORTEST_INTERVAL:
            raise _errors.unsupported_error(
                f"{self.name!r} asks for the shortest Bayesian interval rather than the "
                f"central one, which this reader does not work out"
            )
        alpha, beta = self._priors(method, passed.shape, flow)
        a, b = (passed + alpha).ravel(), (total - passed + beta).ravel()
        return [_central(float(x), float(y), level) for x, y in zip(a, b, strict=False)]

    def errors(
        self, level: float | None = None, method: str | None = None, flow: bool = False
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """How far each end of the interval is from the efficiency: the error bars."""
        values = self.values(flow, method)
        low, high = self.intervals(level, method, flow)
        return values - low, high - values

    # -- booking and filling ----------------------------------------------------

    @classmethod
    def book(cls, name: str, *axes: Any, title: str = "") -> Efficiency:
        """An empty efficiency of one, two or three axes, as ROOT's constructors make one.

            >>> eff = Efficiency.book("trigger", (20, 0, 100))    # TEfficiency(..., 20, 0, 100)

        The axes are given as :meth:`Histogram.book` takes them. The two
        histograms are named and titled as ROOT names them - ``trigger_total``
        and ``trigger_passed``, the title with `` (total)`` and `` (passed)``
        after it - and the settings are ROOT's defaults: Clopper-Pearson at
        one sigma, and a flat prior.
        """
        from .hist import Histogram

        main, _titles = split_title(title)
        total = Histogram.book(f"{name}_total", *axes, title=_suffixed(title, " (total)"))
        passed = Histogram.book(f"{name}_passed", *axes, title=_suffixed(title, " (passed)"))
        return cls("TEfficiency", _members(name, main, passed, total, 0))

    @classmethod
    def from_histograms(
        cls, passed: Histogram, total: Histogram, name: str | None = None
    ) -> Efficiency:
        """``TEfficiency(passed, total)``: an efficiency from two histograms already filled.

        They must be binned alike, and what passed can be no more than what
        was tried in any bin, flow bins included - ROOT's ``CheckConsistency``.
        Both are copied, and renamed after the efficiency, which is called
        ``name`` or, as ROOT calls it, ``total``'s name with ``_clone`` after.
        Histograms filled with weights make an efficiency that says so.
        """
        from .hist import Histogram

        for histogram in (passed, total):
            if not isinstance(histogram, Histogram) or histogram.kind != "COUNT":
                raise TypeError(
                    "an efficiency is made from two histograms of counts, what passed and what "
                    f"was tried; a {type(histogram).__name__} of kind "
                    f"{getattr(histogram, 'kind', None)!r} is not one"
                )
        compatible(passed, total)
        over = int(np.count_nonzero(passed.values(flow=True) > total.values(flow=True)))
        if over:
            raise ValueError(
                f"{passed.name!r} holds more than {total.name!r} in {over} bins, and what "
                f"passed must be a part of what was tried, bin by bin, flow bins included"
            )
        called = name or f"{total.name}_clone"
        bits = USE_WEIGHTS if _filled_with_weights(passed, total) else 0
        members = _members(
            called,
            "efficiency",
            passed.copy(f"{called}_passed"),
            total.copy(f"{called}_total"),
            bits,
        )
        return cls("TEfficiency", members)

    def fill(
        self, passed: Any, x: Any, y: Any = None, z: Any = None, *, weight: Any = None
    ) -> None:
        """``Fill`` - or ``FillWeighted``, given a weight - for every entry.

            >>> eff.fill(fired, pt)                                   # doctest: +SKIP

        ``passed`` says, entry by entry, whether it passed; every entry goes
        into the total and the ones that passed into the passed histogram,
        with ROOT's bookkeeping in both. A weight, even of one, is ROOT's
        ``FillWeighted``: the efficiency is marked as weighted, and both
        histograms keep the squares of their weights from then on.
        """
        given = [value for value in (x, y, z) if value is not None]
        if len(given) != len(self.axes):
            raise ValueError(
                f"{self.name!r} has {len(self.axes)} axes, and filling it takes whether each "
                f"entry passed and then one coordinate per axis, not {len(given)}"
            )
        flat, weights = arrays([passed, *given], weight)
        if weight is not None:
            self._use_weights()
        chosen = flat[0] != 0
        coordinates = flat[1:]
        fill_histogram(self.total, coordinates, weights)
        fill_histogram(self.passed, [value[chosen] for value in coordinates], weights[chosen])

    def _use_weights(self) -> None:
        """``SetUseWeightedEvents``: say so, and keep the squares of the weights in both."""
        named = self.members["TNamed"]
        named["fBits"] = int(named.get("fBits", FRESH)) | USE_WEIGHTS
        self.total._ensure_sumw2()
        self.passed._ensure_sumw2()

    def to_numpy(self, flow: bool = False) -> tuple[np.ndarray[Any, Any], ...]:
        """The efficiency and each axis's edges, the way :func:`numpy.histogram` gives them."""
        return (self.values(flow), *self.total.to_numpy(flow)[1:])
