# Executed verification

The delivered implementation was checked on 2026-11-15:

- 35 automated financial, numerical and statistical tests passed.
- The full Q1–Q16 study completed with 200,000 main paths and 10,000 pilot paths.
- Its explicit ATM and sampled-strike-grid precision criteria were met.
- The independent validator reconciled analytic moments/discounting, saved
  pilot and baseline samples, regression coefficients, nested convergence,
  intervals, TW curves and paired parity without importing the pricing package.
- The quick study and the preserved `code_final.py` entry-point name ran.
- A wheel was built and the installed command was tested outside the checkout.
- Original uploaded files and previous repository sources were preserved.

Execution evidence is in `results/tests.log`, `full_run.log`, `validation.log`,
`version_audit.log`, and `results/full/environment.json`. GitHub Actions
provides a separate remote check; its configured presence does not by itself
assert a successful remote run.

A passing test suite does not turn a lognormal moment approximation into an
exact arithmetic-average price. Nor does it remove rare-event limitations
of normal Monte Carlo confidence intervals.
