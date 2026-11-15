# Arithmetic Asian Options — PRB222

[![Python checks](https://github.com/TahaKHN-NOUS/Asian-stocks/actions/workflows/checks.yml/badge.svg)](https://github.com/TahaKHN-NOUS/Asian-stocks/actions/workflows/checks.yml)

Pricing arithmetic-average Asian options under Black–Scholes, comparing
Turnbull–Wakeman moment matching with Monte Carlo and variance reduction.
The study follows **Q1–Q16** of the [project brief](originals/uploaded/Asian_Options.pdf).

**El Mehdi En-Nahas · Jude Nemer Khazzaka · Taha Khn-nous · Rayane Lallouch**

## Main result

For a call with S0 = K = 1, r = 1%, sigma = 30%, T = 0.5 years, and 126 fixings:

| Method | Price | 90% confidence interval |
|---|---:|---|
| Plain Monte Carlo | 0.0501779 | [0.0498862, 0.0504696] |
| Geometric-control Monte Carlo | **0.0502001** | **[0.0501920, 0.0502082]** |
| Discrete Turnbull–Wakeman | 0.0503234 | Deterministic approximation |
| Continuous Turnbull–Wakeman | 0.0500246 | Different averaging convention |

The controlled estimate uses **200,000 pricing paths** and a separate
**10,000-path pilot**. Its empirical variance is about **1,294 times smaller**
than the plain estimator on the same pricing paths. At these parameters, the
TW approximation error is larger than the remaining Monte Carlo uncertainty.
This does not make Monte Carlo an exact price, or imply that TW always errs
in the same direction.

![Strike dependence and approximation error](results/full/figures/q9_strike.png)

[Results and interpretation](docs/RESULTS.md) include the volatility sweep,
fixing-frequency comparison, timing measurements, and parity controls.

## Run the project

Python 3.11 or newer:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m unittest discover -v
```

On Windows, activate the environment with `.venv\Scripts\activate`.
The lock file records tested direct dependencies; it is not a complete
transitive environment lock.

Price one option:

```sh
python -m asian_options price --strike 1 --volatility 0.3 --fixings 126
python -m asian_options price --kind put --strike 1.1 --paths 100000
```

The command reports TW and the Monte Carlo estimates, standard errors,
90% intervals, and counts of positive raw target payoffs.

Run a short study or reproduce the full experiment:

```sh
python -m asian_options study --quick --output results/quick
python -m asian_options study
python scripts/validate_results.py
python scripts/write_report.py
```

The original entry-point name remains available:

```sh
python code_final.py --quick --output results/quick
```

Figures are saved as PNG and PDF; numerical results are CSV/JSON. Commands
work offline after dependencies are installed. Full results are included.

## Method

Under the risk-neutral measure:

$$
S_t=S_0\exp\left((r-\tfrac12\sigma^2)t+\sigma W_t\right),
\qquad
A_N=\frac1N\sum_{i=1}^N S_{iT/N}.
$$

The arithmetic call price is $e^{-rT}E[(A_N-K)^+]$. Time zero is excluded
from the average; maturity is included. Brownian increments are generated
using **Box–Muller from uniform draws only**, as required by the brief.
GBM is simulated exactly at the fixing dates; there is no Euler time-step
approximation to confuse with averaging discretization.

TW replaces the arithmetic average by a lognormal variable with the same
mean and variance. If $m=E[A]$, $v=\operatorname{Var}(A)$, and
$s_A^2=\log(1+v/m^2)$:

$$
C_{TW}=e^{-rT}\left[m\Phi(d_1)-K\Phi(d_2)\right],
\quad d_1=\frac{\log(m/K)+s_A^2/2}{s_A},\quad d_2=d_1-s_A.
$$

The discount rate remains **r**, not the synthetic drift of the lognormal
approximation. Discrete moments use exact O(N) covariance sums. Continuous
variance uses a stable covariance-integral representation evaluated by
32-point Gauss–Legendre quadrature in each dimension, avoiding removable
singularities in the printed moment formula.

For the geometric payoff $Y$, whose price is known analytically, the control
estimator is

$$
\widehat C_{CV}=\frac1M\sum_{j=1}^{M}
\left[X_j-\widehat\beta(Y_j-E[Y])\right].
$$

The coefficient is fitted on an **independent pilot**, then held fixed on the
pricing sample. This preserves unbiasedness conditional on the pilot and
makes the usual main-sample standard error meaningful.

Q15–Q16 also use

$$
C-P=e^{-rT}\left(E[A_N]-K\right).
$$

The study compares an arithmetic-mean control, a two-control regression,
pricing through the opposite option, and a parity switch based on theoretical
moneyness. These methods target the same arithmetic option price.

[Mathematical derivations](docs/MATHEMATICS.md) cover the seasoned-option
reduction, geometric-average distribution, control expectations, and parity.

## Assignment coverage

| Questions | Implementation / explanation |
|---|---|
| Q1–Q2 | Exact GBM and seasoned contracts: `pricing.py`, `monte_carlo.py`, mathematical notes |
| Q3–Q4 | Continuous/discrete TW and stable moments: `pricing.py` |
| Q5–Q7 | Uniform-only simulation, exact geometric price, independent-pilot control |
| Q8 | Nested-sample convergence and pointwise 90% intervals |
| Q9–Q10 | Strike K in [0,2] and volatility sigma in [0,0.8], including endpoints |
| Q11–Q12 | Continuous, daily, weekly, monthly averaging and MC–TW gaps |
| Q13–Q14 | Repeated timing measurements and numerical conclusions |
| Q15–Q16 | Call–put parity, opposite-option estimation, and additional controls |

## Structure

```text
asian_options/       Pricing, simulation, study runner, and figures
code_final.py        Short entry point for the study
scripts/             Original-version audit, independent validation, report
tests/              Financial identities, edge cases, and simulation checks
results/full/        Executed CSVs, metadata, baseline samples, and figures
docs/               Mathematics, results, version review, reproduction guide
originals/           Unmodified uploaded files and previous repository versions
.github/workflows/   Automated tests and end-to-end checks
```

The functions accept parameters explicitly; there is no global market state.
Simulation is batched so it does not retain every price path in memory.
The baseline path averages and independent pilot are saved for inspection.

The delivered version passes **35 automated tests** and an independent
reconciliation of saved baseline samples, prices, intervals, and parity.

## Which original version?

Among the attached files, **`jude_test.py` is the soundest numerical starting
point for its implemented questions**. It is not a complete Q1–Q16 solution.
`Projet.py` is a useful continuous-pricing fragment. The longer scripts require
corrections, and the previous repository's `code_final.py` incorrectly used
the synthetic rate for discounting TW and geometric payoffs.

All originals are retained unchanged. The [version review](docs/VERSION_REVIEW.md)
and [numerical audit](results/version_audit.csv) explain the decision without
relying on filenames or script length.

## Interpretation and limits

The confidence intervals measure simulation uncertainty, not TW approximation
error or model risk. They are pointwise, not simultaneous bands. Strikes share
paths; volatility scenarios use common random numbers. The geometric pilot is
independent of every pricing sample.

Rare-event payoffs can give unreliable normal intervals. Zero observed payoffs
and a zero estimated standard error do not prove a zero price; this also applies
to rare opposite-side payoffs in parity estimates. Event counts are recorded.
The precision targets concern absolute MC error at the sampled parameters,
not uniform relative accuracy for deeply out-of-the-money contracts.

The model has constant rates and volatility, no dividends, and no market
calibration. Results concern the stated European-style Asian contracts under
risk-neutral Black–Scholes. They are not trading or hedging performance claims.
