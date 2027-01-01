"""Turn percentile or per-value forecasts into a CDF that Metaculus accepts.

The standardisation step (minimum slope, per-bin cap, open and closed bounds) follows the
rules in the Metaculus API documentation and is adapted from Metaculus/metac-bot-template
(MIT licence, copyright 2024 Metaculus).
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
# The site asks for a rise of at least 0.01 over the whole range; the extra keeps rounding from falling short.
MIN_SLOPE = 0.0104


class Scale:
    """Maps real values to positions on the question's 0..1 axis (linear or log)."""

    def __init__(self, scaling: dict, open_lower: bool, open_upper: bool, discrete: bool):
        self.lo = float(scaling["range_min"])
        self.hi = float(scaling["range_max"])
        zp = scaling.get("zero_point")
        self.zero = None if zp is None else float(zp)
        self.open_lower, self.open_upper = bool(open_lower), bool(open_upper)
        n = scaling.get("inbound_outcome_count")
        self.bins = int(n) if (discrete and n) else 200
        self.size = self.bins + 1

    def to_location(self, value: float) -> float:
        if self.zero is None:
            return (value - self.lo) / (self.hi - self.lo)
        ratio = (self.hi - self.zero) / (self.lo - self.zero)
        x = (value - self.lo) * (ratio - 1) / (self.hi - self.lo) + 1
        return math.log(max(x, 1e-12)) / math.log(ratio)

    def to_value(self, loc: float) -> float:
        if self.zero is None:
            return self.lo + (self.hi - self.lo) * loc
        ratio = (self.hi - self.zero) / (self.lo - self.zero)
        return self.lo + (self.hi - self.lo) * (ratio ** loc - 1) / (ratio - 1)

    def bin_values(self) -> list[float]:
        """Centre of each bin: the possible answers of a discrete question."""
        w = (self.hi - self.lo) / self.bins
        return [self.lo + w * (i + 0.5) for i in range(self.bins)]


def clean_percentiles(points: dict[float, float]) -> list[tuple[float, float]]:
    """Sort by percentile, drop unusable entries, and force the values to increase."""
    pts = sorted((float(p), float(v)) for p, v in points.items()
                 if 0 < float(p) < 100 and math.isfinite(float(v)))
    if len(pts) < 3:
        raise ValueError(f"need at least 3 percentiles, got {len(pts)}")
    values = [v for _, v in pts]
    if any(b < a for a, b in zip(values, values[1:])):
        raise ValueError("percentile values must not decrease")
    span = max(values[-1] - values[0], abs(values[-1]) * 1e-6, 1e-9)
    out, last = [], None
    for p, v in pts:
        if last is not None and v <= last:
            v = last + span * 1e-4
        out.append((p, v))
        last = v
    return out


def percentiles_to_cdf(points: dict[float, float], scale: Scale,
                       tail_weight: float = 0.07, tail_stretch: float = 2.5) -> list[float]:
    """Join the percentiles with straight lines in z-score space, which gives smooth normal-like
    tails, then mix in a small share of a wider copy so that one surprise is not ruinous."""
    pts = clean_percentiles(points)
    xs = np.array([scale.to_location(v) for _, v in pts])
    zs = np.array([_N.inv_cdf(p / 100) for p, _ in pts])
    for i in range(1, len(xs)):                      # log scales can squeeze neighbours together
        if xs[i] <= xs[i - 1]:
            xs[i] = xs[i - 1] + 1e-9
    z_mid_x = float(np.interp(0.0, zs, xs))

    def z_at(x: float) -> float:
        if x <= xs[0]:
            return zs[0] + (x - xs[0]) * (zs[1] - zs[0]) / (xs[1] - xs[0])
        if x >= xs[-1]:
            return zs[-1] + (x - xs[-1]) * (zs[-1] - zs[-2]) / (xs[-1] - xs[-2])
        return float(np.interp(x, xs, zs))

    grid = np.linspace(0, 1, scale.size)
    main = np.array([_N.cdf(max(-8.0, min(8.0, z_at(x)))) for x in grid])
    wide = np.array([_N.cdf(max(-8.0, min(8.0, z_at(z_mid_x + (x - z_mid_x) / tail_stretch)))) for x in grid])
    return standardize((1 - tail_weight) * main + tail_weight * wide, scale)


def pmf_to_cdf(pmf: list[float], below: float, above: float, scale: Scale,
               uniform_weight: float = 0.02) -> list[float]:
    """Per-value probabilities of a discrete question, plus the mass outside open bounds."""
    p = np.array([max(0.0, float(x)) for x in pmf])
    if len(p) != scale.bins:
        raise ValueError(f"expected {scale.bins} values, got {len(p)}")
    below = max(0.0, float(below)) if scale.open_lower else 0.0
    above = max(0.0, float(above)) if scale.open_upper else 0.0
    total = p.sum() + below + above
    if total <= 0:
        raise ValueError("all probabilities are zero")
    p, below, above = p / total, below / total, above / total
    inside = p.sum()
    p = (1 - uniform_weight) * p + uniform_weight * inside / len(p)
    return standardize(np.concatenate([[below], below + np.cumsum(p)]), scale)


def standardize(cdf: np.ndarray, scale: Scale) -> list[float]:
    cdf = np.clip(np.asarray(cdf, dtype=float), 0, 1)
    cdf = np.maximum.accumulate(cdf)
    lo = 0.0 if scale.open_lower else float(cdf[0])
    hi = 1.0 if scale.open_upper else float(cdf[-1])
    if hi - lo < 1e-9:                                # everything fell outside a closed range
        cdf, lo, hi = np.linspace(0, 1, scale.size), 0.0, 1.0
    f = (cdf - lo) / (hi - lo)
    low_gap = 0.001 if scale.open_lower else 0.0
    high_gap = 0.001 if scale.open_upper else 0.0
    out = (1 - MIN_SLOPE - low_gap - high_gap) * f + MIN_SLOPE * np.linspace(0, 1, scale.size) + low_gap
    return cap_bins(out, scale)


def bin_cap(scale: Scale) -> float:
    return 0.2 * 200 / scale.bins


def cap_bins(cdf: np.ndarray, scale: Scale) -> list[float]:
    """Metaculus limits how much probability one bin may hold; spread any excess over the rest."""
    cap = bin_cap(scale) * 0.95
    pmf = np.diff(cdf)
    inside = pmf.sum()
    if cap < 1 and pmf.max() > cap:
        lo = hi = 1.0
        while np.minimum(cap, hi * pmf).sum() < inside and hi < 1e9:
            hi *= 1.5
        for _ in range(80):
            mid = (lo + hi) / 2
            if np.minimum(cap, mid * pmf).sum() < inside:
                lo = mid
            else:
                hi = mid
        pmf = np.minimum(cap, hi * pmf)
        pmf *= inside / pmf.sum()
    out = np.concatenate([[cdf[0]], cdf[0] + np.cumsum(pmf)])
    if not scale.open_lower:
        out[0] = 0.0
    if not scale.open_upper:
        out[-1] = 1.0
    return [float(x) for x in np.round(out, 10)]


def average_cdfs(cdfs: list[list[float]], scale: Scale) -> list[float]:
    return cap_bins(np.mean(np.array(cdfs), axis=0), scale)


def check_cdf(cdf: list[float], scale: Scale) -> None:
    """The same limits the site enforces. Raises when a forecast would be refused."""
    c = np.array(cdf)
    if len(c) != scale.size:
        raise ValueError(f"CDF has {len(c)} points, expected {scale.size}")
    steps = np.diff(c)
    if steps.min() < 0.01 / 200 * (200 / scale.bins) * 0.999 and steps.min() < 5e-5:
        raise ValueError(f"CDF rises too slowly: {steps.min()}")
    if steps.max() > bin_cap(scale) + 1e-9 and bin_cap(scale) < 1:
        raise ValueError(f"one bin holds too much: {steps.max()}")
    if scale.open_lower and c[0] < 0.001 - 1e-9:
        raise ValueError("open lower bound needs at least 0.1% below")
    if not scale.open_lower and c[0] != 0:
        raise ValueError("closed lower bound must start at 0")
    if scale.open_upper and c[-1] > 0.999 + 1e-9:
        raise ValueError("open upper bound needs at least 0.1% above")
    if not scale.open_upper and c[-1] != 1:
        raise ValueError("closed upper bound must end at 1")


def combine_binary(probs: list[float]) -> float:
    """Average in log-odds, then keep away from the extremes."""
    logits = [math.log(p / (1 - p)) for p in (min(max(x, 0.005), 0.995) for x in probs)]
    p = 1 / (1 + math.exp(-sum(logits) / len(logits)))
    return min(max(p, 0.01), 0.99)


def combine_options(runs: list[dict[str, float]], options: list[str]) -> dict[str, float]:
    mean = np.array([np.mean([r[o] for r in runs]) for o in options], dtype=float)
    mean = np.clip(mean / mean.sum(), 0.01, 0.99)
    mean = mean / mean.sum()
    out = {o: round(float(v), 6) for o, v in zip(options, mean)}
    top = max(out, key=out.get)
    out[top] = round(out[top] + 1 - sum(out.values()), 6)
    return out
