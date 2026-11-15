# Reproducing the study

## Environment and commands

The delivered full run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, and
Matplotlib 3.10.8 on Linux. Exact platform details are in
`results/full/environment.json`. Python 3.11+ is supported; GitHub Actions
runs the tests and a quick study on Python 3.11 and 3.13.

From the checkout:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m unittest discover -v
python -m asian_options study
python scripts/validate_results.py
python scripts/write_report.py
```

The direct-dependency pins capture the tested numerical stack. Transitive
plotting dependencies are not exhaustively locked. Mathematical pricing
results are more portable than wall-clock timings or byte-identical figures.

For a short end-to-end run use `--quick --output results/quick`. Quick mode
uses 10,000 main paths, 2,000 pilot paths, fewer strike/volatility points,
and shorter timing runs. Its output is not the headline full study.

The full study uses 200,000 main paths and 10,000 pilot paths. On the delivered
environment it takes tens of seconds. An optional
`OPENBLAS_NUM_THREADS=1` limits thread overhead for these small regressions;
the delivered run used that setting. No downloads or external data are needed
after installing dependencies.

## Random streams and common paths

The generator is NumPy PCG64 through `default_rng`, with uniform draws only.
The standard normal transform is Box–Muller, using both outputs. At each
pricing call, `SeedSequence(seed).spawn(2)` separates pilot and main streams.

Baseline, convergence and strike studies use root seed 42. Volatility uses
root seed 43, reused across volatility values as common random numbers.
Weekly/monthly comparisons use seeds 226 and 206. Three illustrative paths
use seeds 44, 45, 46. Timing seeds are recorded by the source's fixed rule.
The pilot is always independent of the main pricing sample.

Batch size is 4,096 paths, rounded to an even size to preserve normal-pair
alignment for odd fixing counts. Prefix and batch-size consistency are tested.
Arrays of path averages are retained; full path matrices are processed in
batches. The three displayed full trajectories are separate illustrations.

## Artifacts

| File | Contents |
|---|---|
| `q5_paths.csv` | Three illustrative Brownian/GBM paths including time zero |
| `q8_convergence.csv` | Nested plain/control estimates with 90% intervals |
| `q9_strike.csv` | All estimators, coefficients, gaps, intervals, event counts |
| `q10_volatility.csv` | Volatility sweep including sigma = 0 |
| `q11_fixings.csv` | Continuous/daily/weekly/monthly TW curves |
| `q12_gaps.csv` | Controlled MC minus TW for three fixing grids |
| `q13_timing.csv` | Timing medians, path counts, repetitions and time ratios |
| `q15_parity.csv` | Paired parity estimate, standard error, exact payoff residual |
| `q16_controls.csv` | Geometric, mean, joint and parity control comparison |
| `baseline_samples.npz` | Baseline pilot and main arithmetic/geometric averages |
| `summary.json` | Configuration, precision criterion, baseline results, timing |
| `environment.json` | Numerical versions, RNG, seeds and quadrature order |
| `figures/` | PNG and PDF figures for the numerical study |

`np.load('results/full/baseline_samples.npz')` exposes the saved sample arrays.
They are simulated data, not market observations. No raw market dataset is
required for this project.

## Verification

The unit suite checks independent double covariance sums, continuous moment
limits, true-rate discounting, the one-fixing European limit, exact geometric
parameters, put–call parity, deterministic cases, negative effective strikes,
CDF accuracy, uniform-only sampling, batch/prefix consistency, sampled moments,
pilot independence, control variance reduction, and pointwise intervals.

`scripts/validate_results.py` does not import the pricing package. It derives
moments by independent covariance matrices, recomputes the geometric law,
reconciles baseline saved samples and pilot regression equations, verifies
nested estimates and intervals, and checks TW curves and paired parity.
Monte Carlo means at every other volatility/fixing grid are reproducible
from their seeds, but their complete sample arrays are not all stored.

The original-version audit executes extracted definitions only. It does not
run original plotting blocks or original hardcoded output paths. Use
`python scripts/audit_versions.py` to reproduce `version_audit.csv`.

Checksums record original input bytes and the delivered source version.
Run `sha256sum -c docs/INPUT_CHECKSUMS.sha256` and
`sha256sum -c docs/SOURCE_CHECKSUMS.sha256` from the project root.
Asymmetric rare-event payoffs remain a statistical limitation of normal
intervals even when all implementation checks pass.
