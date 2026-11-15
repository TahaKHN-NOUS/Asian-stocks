"""Moments, lognormal prices, geometric controls, and Asian put-call parity."""
import math

import numpy as np
from scipy.special import exprel, ndtr

# Deterministic quadrature for the continuous covariance integral. No simulation.
_nodes, _weights = np.polynomial.legendre.leggauss(32)
_nodes, _weights = (_nodes + 1) / 2, _weights / 2


def check_parameters(spot, rate, volatility, maturity, fixings):
    if not all(math.isfinite(x) for x in (spot, rate, volatility, maturity)):
        raise ValueError("Parameters must be finite.")
    if spot <= 0 or volatility < 0 or maturity < 0:
        raise ValueError("Require spot > 0, volatility >= 0 and maturity >= 0.")
    if not isinstance(fixings, (int, np.integer)) or isinstance(fixings, bool) or fixings < 1:
        raise ValueError("fixings must be a positive integer.")


def fixing_count(maturity, step):
    """Convert a contractual step to N, rejecting a silently shortened horizon."""
    if not math.isfinite(maturity) or not math.isfinite(step) or maturity <= 0 or step <= 0:
        raise ValueError("maturity and step must be positive and finite.")
    count = round(maturity / step)
    if count < 1 or not math.isclose(count * step, maturity, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError("The fixing step must divide maturity exactly; otherwise supply N.")
    return count


def arithmetic_moments(spot=1.0, rate=0.01, volatility=0.3, maturity=0.5, fixings=126):
    """Return mean and CENTRAL variance of A; None denotes continuous averaging.

    Discrete covariance sums are O(N). The continuous covariance integral uses
    32-point Gauss-Legendre quadrature in each triangular integration dimension.
    expm1 avoids subtraction of almost equal raw second moments at low sigma.
    """
    check_parameters(spot, rate, volatility, maturity, 1 if fixings is None else fixings)
    if fixings is None:
        mean = spot * exprel(rate * maturity)
        u = _nodes[:, None]
        v = u * _nodes[None, :]
        covariance = np.exp(rate * maturity * (u + v)) * np.expm1(volatility**2 * maturity * v)
        variance = 2 * spot**2 * np.sum(_weights[:, None] * _weights[None, :] * u * covariance)
    else:
        times = maturity * np.arange(1, fixings + 1) / fixings
        expected = np.exp(rate * times)
        covariance_factor = expected * np.expm1(volatility**2 * times)
        previous = np.cumsum(covariance_factor) - covariance_factor
        mean = spot * expected.mean()
        variance = spot**2 * (np.sum(expected * covariance_factor) + 2 * np.dot(expected, previous)) / fixings**2
    if not math.isfinite(mean) or not math.isfinite(variance):
        raise ValueError("Moments overflow for these parameters.")
    return float(mean), float(variance)


def lognormal_price(mean, log_variance, strike, rate, maturity, kind="call"):
    """Discount at the TRUE rate, separately from the synthetic lognormal mean."""
    if kind not in ("call", "put") or not math.isfinite(strike):
        raise ValueError("Use call or put and a finite strike.")
    discount = math.exp(-rate * maturity)
    if strike <= 0:
        return discount * (mean - strike) if kind == "call" else 0.0
    if log_variance <= 0:
        return discount * max((mean - strike) * (1 if kind == "call" else -1), 0.0)
    root = math.sqrt(log_variance)
    d1 = (math.log(mean / strike) + log_variance / 2) / root
    d2 = d1 - root
    if kind == "call":
        return float(discount * (mean * ndtr(d1) - strike * ndtr(d2)))
    return float(discount * (strike * ndtr(-d2) - mean * ndtr(-d1)))


def tw_price(strike=1.0, *, spot=1.0, rate=0.01, volatility=0.3, maturity=0.5,
             fixings=126, kind="call"):
    mean, variance = arithmetic_moments(spot, rate, volatility, maturity, fixings)
    return lognormal_price(mean, math.log1p(variance / mean**2), strike, rate, maturity, kind)


def geometric_parameters(spot=1.0, rate=0.01, volatility=0.3, maturity=0.5, fixings=126):
    """Mean and variance of log G; fixings are T/N,...,T, excluding S(0)."""
    check_parameters(spot, rate, volatility, maturity, fixings)
    mean_log = math.log(spot) + (rate - volatility**2 / 2) * maturity * (fixings + 1) / (2 * fixings)
    variance_log = volatility**2 * maturity * (fixings + 1) * (2 * fixings + 1) / (6 * fixings**2)
    return mean_log, variance_log


def geometric_price(strike=1.0, *, spot=1.0, rate=0.01, volatility=0.3, maturity=0.5,
                    fixings=126, kind="call"):
    m, v = geometric_parameters(spot, rate, volatility, maturity, fixings)
    return lognormal_price(math.exp(m + v / 2), v, strike, rate, maturity, kind)


def asian_parity(strike=1.0, *, spot=1.0, rate=0.01, volatility=0.3, maturity=0.5, fixings=126):
    mean, _ = arithmetic_moments(spot, rate, volatility, maturity, fixings)
    return math.exp(-rate * maturity) * (mean - strike)


def seasoned_terms(strike, maturity, start, past_average):
    """Q2: price = weight * future_price(adjusted_strike), for continuous averages."""
    if not all(math.isfinite(x) for x in (strike, maturity, start, past_average)):
        raise ValueError("Seasoned-option inputs must be finite.")
    if maturity <= 0 or start > 0 or past_average <= 0:
        raise ValueError("Require maturity > 0, start <= 0, past_average > 0.")
    return maturity / (maturity - start), (strike * (maturity - start) + start * past_average) / maturity


def normal_cdf_as(x):
    """Optional Abramowitz-Stegun approximation from the assignment appendix."""
    x = np.asarray(x, dtype=float)
    t = 1 / (1 + 0.2316419 * np.abs(x))
    p = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    positive = 1 - np.exp(-x*x/2) * p / math.sqrt(2*math.pi)
    return np.where(x >= 0, positive, 1-positive)
