# Numerical results

Default call: S0 = K = 1, r = 0.01, sigma = 0.3, T = 0.5 years, 126 equally weighted fixings at T/N,...,T.

The run uses 200,000 independent main paths and a separate 10,000-path pilot. All intervals below are pointwise, asymptotic 90% intervals.

| Estimator | Price | Standard error | 90% interval |
|---|---:|---:|---|
| plain | 0.050177905 | 0.000177329 | [0.049886224, 0.050469586] |
| geometric | 0.050200090 | 0.000004930 | [0.050191981, 0.050208199] |
| mean | 0.050110005 | 0.000082593 | [0.049974152, 0.050245859] |
| combined | 0.050199320 | 0.000004884 | [0.050191285, 0.050207354] |
| via_parity | 0.050196205 | 0.000003940 | [0.050189724, 0.050202685] |
| parity_switch | 0.050196205 | 0.000003940 | [0.050189724, 0.050202685] |

Discrete TW: **0.050323431**. Continuous TW: **0.050024567**.
Exact discrete geometric call: **0.048235811**.

At K = 1, geometric-control MC − discrete TW is **-0.000123341**, with a pointwise 90% interval [-0.000131451, -0.000115232]. The default TW value lies outside this MC interval. Its relative difference from the controlled estimate is about 0.246%.

The empirical variance reduction is **1293.7×**, comparing plain and controlled payoffs on the same main paths. This is a variance ratio, not an execution-time speedup.

## Precision criterion (Q9)

ATM 90% halfwidth <= 1e-5; maximum sampled strike-grid halfwidth <= 2e-5 (S0=1).
Achieved ATM halfwidth: 8.11e-06; largest halfwidth on the sampled strike grid: 1.25e-05. Criteria met: **True**.

There are 17 sampled strikes with fewer than 30 positive target payoffs. Normal intervals there can be unreliable; a zero estimated standard error is not proof of zero option value. Parity-based estimates can likewise have rare opposite-side payoffs. Counts of both target and opposite-side events are saved.

## Fixing frequency (Q11–Q12)

| Fixings | TW | Geometric-control MC | 90% halfwidth | MC − TW |
|---:|---:|---:|---:|---:|
| 126 | 0.050323431 | 0.050200090 | 0.000008109 | -0.000123341 |
| 26 | 0.051471178 | 0.051359507 | 0.000008343 | -0.000111671 |
| 6 | 0.056264943 | 0.056158171 | 0.000009420 | -0.000106772 |

Coarser end-point fixing grids raise the default call price in this experiment. This is a result for the stated parameters, not a universal monotonicity theorem. Continuous TW is a reference approximation, not an exact continuous-arithmetic price.

## Computation time (Q13)

| Fixings | Main / pilot paths | MC seconds | TW seconds | Time ratio |
|---:|---:|---:|---:|---:|
| 126 | 50,000 / 10,000 | 0.269230 | 0.00001806 | 14907× |
| 26 | 50,000 / 10,000 | 0.055027 | 0.00001792 | 3071× |
| 6 | 50,000 / 10,000 | 0.017278 | 0.00001735 | 996× |

Times are hardware-dependent medians. MC includes simulation, the independent pilot, coefficient fitting, and geometric-control estimation. TW includes moment calculation and the lognormal payoff formula. Imports, plotting, and file output are excluded.

## Conclusion (Q14–Q16)

TW is useful for fast indicative pricing. Here its approximation error is measurable once Monte Carlo variance is reduced. Monte Carlo precision and fixing-grid effects are distinct sources of error; a narrow confidence interval does not validate TW or a different fixing convention.

Put–call parity gives a known discounted arithmetic-mean control and an alternative estimator through the opposite option. Switching to the opposite geometric-controlled payoff when the target is in the money helps avoid unnecessary payoff variance. The switch uses theoretical moneyness, not a favorable realized standard error. A two-control regression is also reported; it is not guaranteed to outperform every alternative for a finite pilot.

No claim is made about market calibration, hedging, dividends, transaction costs, or a model beyond risk-neutral Black–Scholes. The plots use common paths across strikes, common random numbers across volatility, and separate simulations for different fixing grids. Bands are pointwise, not simultaneous, and estimates across a curve are correlated.
