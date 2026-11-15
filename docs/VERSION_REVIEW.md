# Review of the initial versions

The four uploaded scripts were checked against the PRB222 brief and independent
moment/covariance identities. The existing repository also contained a fifth
script, `code_final.py`, whose name alone does not establish correctness.

## Decision

**Use `jude_test.py` as the numerical starting reference for its implemented
Q4–Q7 routines.** Its default discrete TW and exact geometric formulas agree
with independent calculations. It already uses Box–Muller and a geometric
control. It remains a fragment: it does not cover the complete brief, uses
same-sample coefficient fitting, and lacks robust zero-rate/zero-volatility
handling and complete study automation. No initial file is a fully reliable
Q1–Q16 implementation as supplied.

| File | Useful content | Main limitations |
|---|---|---|
| `Projet.py` | Continuous TW at the default parameters | One pricing function, no simulation/study, singular rate limits |
| `jude_test.py` | Sound default discrete TW, uniform-only MC, exact geometric price, geometric control | Partial coverage, same-sample beta, 95% plain interval rather than the requested 90%, edge-case singularities |
| `test-rayane.py` | Early continuous/discrete formulas and path helpers | `np.cumsm` runtime error; direct normal draws violate the brief's uniform-only constraint |
| `code-rayane.py` | Broad Q1–Q12 study and uniform-only simulation | Global-parameter coupling, zero-rate cross terms dropped, hardcoded output path, no Q13–Q16 completion |
| Repository `code_final.py` | Q1–Q16 structure, team attribution, figures and parity ideas | Synthetic-rate discounting changes TW and geometric prices; zero-rate singularities; same-sample controls; avoids some required endpoints |

## The main discounting error

In the previous `code_final.py`, `bs_call_put` returns a standard Black–Scholes
price discounted at its supplied rate. TW supplies rA and the geometric formula
supplies rE, while the contract must be discounted at the real risk-free r.
The missing adjustment is exp((r_synthetic − r)T).

At the default parameters:

| Quantity | Previous `code_final.py` | Correct value |
|---|---:|---:|
| Discrete TW call | 0.050448475 | 0.050323431 |
| Exact geometric call | 0.048537393 | 0.048235811 |

A wrong geometric expectation biases the control-variate price by beta times
the expectation error. More simulation paths do not remove this bias. Merely
running the longest script without errors would therefore be insufficient.

`code-rayane.py` uses the true global rate in its regular pricing branch; its
default price differs slightly because it uses the permitted appendix CDF.
That small, bounded CDF difference is not classified as a formula error.
Its zero-rate branch and generic simulator parameter coupling are separate,
substantive issues. Some parameter sweeps implement their own simulations, so
the generic coupling issue should not be assumed to invalidate every plot.

## Reproducible audit and preservation

Run `python scripts/audit_versions.py` for the checked cases in
`results/version_audit.csv`. The audit extracts function definitions without
executing original top-level plots or their hardcoded file writes. The reference
moments are independently checked by double covariance sums in the test suite.

Previous repository files are retained under `originals/repository/`; uploaded
files and the brief are retained under `originals/uploaded/`. Their byte
checksums are recorded. Git history is preserved from original commit
`766d89004f3ab0d21994f368630f5d70032d44b3`.

Original `code_final.py` credits El Mehdi En-Nahas, Jude Nemer Khazzaka,
Taha Khn-nous, and Rayane Lallouch. Those credits are retained in the project.
