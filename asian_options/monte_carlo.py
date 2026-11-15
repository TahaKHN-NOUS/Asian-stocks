"""Exact GBM sampling from uniform draws, and independent-pilot controls."""
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtri

from .pricing import arithmetic_moments, asian_parity, check_parameters, geometric_price


@dataclass
class Estimate:
    price: float
    standard_error: float
    ci_low: float
    ci_high: float
    paths: int
    confidence: float
    positive_payoffs: int

    def to_dict(self):
        return asdict(self)


def box_muller(count, rng):
    if not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("count must be a nonnegative integer.")
    # 1-U is in (0,1], avoiding log(0) without clipping the normal tails.
    uniforms = rng.random(((count + 1) // 2, 2))
    radius = np.sqrt(-2 * np.log(1 - uniforms[:, 0]))
    angle = 2 * np.pi * uniforms[:, 1]
    normal = np.empty(2 * len(uniforms))
    normal[0::2] = radius * np.cos(angle)
    normal[1::2] = radius * np.sin(angle)
    return normal[:count]


def simulate_path(rng, *, spot=1.0, rate=0.01, volatility=0.3, maturity=0.5, fixings=126):
    """One Brownian/GBM path including time zero, for Q1 and Q5 illustrations."""
    check_parameters(spot, rate, volatility, maturity, fixings)
    times = maturity * np.arange(fixings+1) / fixings
    brownian = np.concatenate(([0.], np.cumsum(math.sqrt(maturity/fixings)*box_muller(fixings,rng))))
    prices = spot*np.exp((rate-volatility**2/2)*times+volatility*brownian)
    return times, brownian, prices


def simulate_averages(paths, rng, *, spot=1.0, rate=0.01, volatility=0.3,
                      maturity=0.5, fixings=126, batch_size=4096):
    check_parameters(spot, rate, volatility, maturity, fixings)
    if not isinstance(paths, (int, np.integer)) or paths < 2:
        raise ValueError("At least two paths are required.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    # Even batches preserve the normal-stream pairing for odd fixing counts.
    batch_size = max(2, 2 * (batch_size // 2))
    arithmetic, geometric = np.empty(paths), np.empty(paths)
    step = maturity / fixings
    if volatility == 0 or maturity == 0:
        values = spot * np.exp(rate * step * np.arange(1, fixings + 1))
        arithmetic.fill(values.mean())
        geometric.fill(np.exp(np.log(values).mean()))
        return arithmetic, geometric
    for first in range(0, paths, batch_size):
        size = min(batch_size, paths - first)
        log_paths = box_muller(size * fixings, rng).reshape(size, fixings)
        log_paths *= volatility * math.sqrt(step)
        log_paths += (rate - volatility**2 / 2) * step
        np.cumsum(log_paths, axis=1, out=log_paths)
        log_paths += math.log(spot)
        geometric[first:first+size] = np.exp(log_paths.mean(axis=1))
        np.exp(log_paths, out=log_paths)
        arithmetic[first:first+size] = log_paths.mean(axis=1)
    return arithmetic, geometric


def payoff(average, strike, *, rate=0.01, maturity=0.5, kind="call"):
    if kind not in ("call", "put") or not math.isfinite(strike):
        raise ValueError("Use call or put and a finite strike.")
    return math.exp(-rate * maturity) * np.maximum((average-strike) * (1 if kind == "call" else -1), 0)


def controls(averages, strike, parameters, kind="call"):
    a, g = averages
    y = np.column_stack((payoff(g, strike, rate=parameters['rate'], maturity=parameters['maturity'], kind=kind),
                         math.exp(-parameters['rate']*parameters['maturity']) * a))
    mean, _ = arithmetic_moments(**parameters)
    expectations = np.array((geometric_price(strike, kind=kind, **parameters),
                             math.exp(-parameters['rate']*parameters['maturity']) * mean))
    return y, expectations


def fit_controls(pilot, strike, parameters, kind="call"):
    """Fit on a separate pilot only; return beta for geo, mean, and both controls."""
    x = payoff(pilot[0], strike, rate=parameters['rate'], maturity=parameters['maturity'], kind=kind)
    y, _ = controls(pilot, strike, parameters, kind)
    centered = y-y.mean(axis=0)
    scale = np.sqrt(np.mean(centered**2, axis=0))
    active = scale > 1e-14 * max(1, abs(x.mean()))
    beta_geo, beta_mean, beta_both = np.zeros(2), np.zeros(2), np.zeros(2)
    for index, beta in ((0, beta_geo), (1, beta_mean)):
        if active[index]:
            beta[index] = np.dot(centered[:, index], x-x.mean()) / np.dot(centered[:, index], centered[:, index])
    if active.any():
        design = centered[:, active] / scale[active]
        fitted = np.linalg.lstsq(design, x-x.mean(), rcond=1e-12)[0]
        beta_both[active] = fitted / scale[active]
    return {"plain": np.zeros(2), "geometric": beta_geo, "mean": beta_mean, "combined": beta_both}


def adjusted_payoffs(averages, strike, parameters, beta, kind="call"):
    x = payoff(averages[0], strike, rate=parameters['rate'], maturity=parameters['maturity'], kind=kind)
    y, expectations = controls(averages, strike, parameters, kind)
    return x - beta[0] * (y[:, 0]-expectations[0]) - beta[1] * (y[:, 1]-expectations[1])


def summarize(values, confidence=0.90, positive_payoffs=None):
    if not 0 < confidence < 1 or len(values) < 2:
        raise ValueError("Require 0 < confidence < 1 and at least two paths.")
    price = float(np.mean(values))
    standard_error = 0.0 if np.ptp(values) == 0 else float(np.std(values, ddof=1) / math.sqrt(len(values)))
    halfwidth = float(ndtri((1+confidence)/2)) * standard_error
    return Estimate(price, standard_error, price-halfwidth, price+halfwidth, len(values), confidence,
                    int(np.count_nonzero(values > 0)) if positive_payoffs is None else positive_payoffs)


def sample_pair(paths=200000, pilot_paths=10000, seed=42, **parameters):
    if not isinstance(pilot_paths, (int, np.integer)) or pilot_paths < 2:
        raise ValueError("pilot_paths must be an integer >= 2.")
    pilot_seed, main_seed = np.random.SeedSequence(seed).spawn(2)
    pilot = simulate_averages(pilot_paths, np.random.default_rng(pilot_seed), **parameters)
    main = simulate_averages(paths, np.random.default_rng(main_seed), **parameters)
    return pilot, main


def estimate_from_samples(pilot, main, strike, parameters, *, kind="call", confidence=0.90):
    coefficients = fit_controls(pilot, strike, parameters, kind)
    positive = int(np.count_nonzero(payoff(main[0], strike, rate=parameters['rate'], maturity=parameters['maturity'], kind=kind)))
    results = {name: summarize(adjusted_payoffs(main, strike, parameters, beta, kind), confidence, positive)
               for name, beta in coefficients.items()}
    other_kind = "put" if kind == "call" else "call"
    other_beta = fit_controls(pilot, strike, parameters, other_kind)["geometric"]
    via_parity = adjusted_payoffs(main, strike, parameters, other_beta, other_kind)
    via_parity += (1 if kind == "call" else -1) * asian_parity(strike, **parameters)
    results["via_parity"] = summarize(via_parity, confidence, positive)
    mean, _ = arithmetic_moments(**parameters)
    in_the_money = strike < mean if kind == "call" else strike > mean
    results["parity_switch"] = results["via_parity"] if in_the_money else results["geometric"]
    return results, coefficients


def price_mc(strike=1.0, *, paths=200000, pilot_paths=10000, seed=42, confidence=0.90,
             kind="call", spot=1.0, rate=0.01, volatility=0.3, maturity=0.5, fixings=126):
    parameters = dict(spot=spot, rate=rate, volatility=volatility, maturity=maturity, fixings=fixings)
    pilot, main = sample_pair(paths, pilot_paths, seed, **parameters)
    return estimate_from_samples(pilot, main, strike, parameters, kind=kind, confidence=confidence)[0]
