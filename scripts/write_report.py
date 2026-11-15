"""Write the project results note from the executed CSV/JSON artifacts."""
import csv
import json
from pathlib import Path


def main():
    root=Path('results/full')
    summary=json.loads((root/'summary.json').read_text())
    base=summary['baseline']
    with open(root/'q12_gaps.csv',newline='') as file:grids=list(csv.DictReader(file))
    lines=['# Numerical results', '',
        'Default call: S0 = K = 1, r = 0.01, sigma = 0.3, T = 0.5 years, 126 equally weighted fixings at T/N,...,T.', '',
        f"The run uses {summary['main_paths']:,} independent main paths and a separate {summary['pilot_paths']:,}-path pilot. All intervals below are pointwise, asymptotic 90% intervals.", '',
        '| Estimator | Price | Standard error | 90% interval |','|---|---:|---:|---|']
    for name in ('plain','geometric','mean','combined','via_parity','parity_switch'):
        p,se,h=base[name],base[name+'_se'],base[name+'_halfwidth90']
        lines.append(f'| {name} | {p:.9f} | {se:.9f} | [{p-h:.9f}, {p+h:.9f}] |')
    lines += ['',f"Discrete TW: **{base['tw']:.9f}**. Continuous TW: **{summary['tw_continuous']:.9f}**.",
        f"Exact discrete geometric call: **{summary['geometric_exact']:.9f}**.", '',
        f"At K = 1, geometric-control MC − discrete TW is **{base['gap']:.9f}**, with a pointwise 90% interval [{base['gap_low90']:.9f}, {base['gap_high90']:.9f}]. The default TW value lies outside this MC interval. Its relative difference from the controlled estimate is about {abs(base['gap'])/base['geometric']*100:.3f}%.", '',
        f"The empirical variance reduction is **{summary['geometric_variance_reduction']:.1f}×**, comparing plain and controlled payoffs on the same main paths. This is a variance ratio, not an execution-time speedup.", '',
        '## Precision criterion (Q9)', '',
        summary['precision_criterion']+'.',
        f"Achieved ATM halfwidth: {base['geometric_halfwidth90']:.3g}; largest halfwidth on the sampled strike grid: {summary['maximum_strike_halfwidth90']:.3g}. Criteria met: **{summary['precision_achieved']}**.", '',
        f"There are {summary['rare_event_strike_points']} sampled strikes with fewer than 30 positive target payoffs. Normal intervals there can be unreliable; a zero estimated standard error is not proof of zero option value. Parity-based estimates can likewise have rare opposite-side payoffs. Counts of both target and opposite-side events are saved.", '',
        '## Fixing frequency (Q11–Q12)', '',
        '| Fixings | TW | Geometric-control MC | 90% halfwidth | MC − TW |',
        '|---:|---:|---:|---:|---:|']
    for n in (126,26,6):
        row=next(x for x in grids if int(x['fixings'])==n and float(x['strike'])==1)
        lines.append(f"| {n} | {float(row['tw']):.9f} | {float(row['geometric']):.9f} | {float(row['geometric_halfwidth90']):.9f} | {float(row['gap']):.9f} |")
    lines += ['', 'Coarser end-point fixing grids raise the default call price in this experiment. This is a result for the stated parameters, not a universal monotonicity theorem. Continuous TW is a reference approximation, not an exact continuous-arithmetic price.', '',
        '## Computation time (Q13)', '',
        '| Fixings | Main / pilot paths | MC seconds | TW seconds | Time ratio |',
        '|---:|---:|---:|---:|---:|']
    for row in summary['timing']:
        lines.append(f"| {row['fixings']} | {row['main_paths']:,} / {row['pilot_paths']:,} | {row['mc_seconds']:.6f} | {row['tw_seconds']:.8f} | {row['speed_ratio']:.0f}× |")
    lines += ['', 'Times are hardware-dependent medians. MC includes simulation, the independent pilot, coefficient fitting, and geometric-control estimation. TW includes moment calculation and the lognormal payoff formula. Imports, plotting, and file output are excluded.', '',
        '## Conclusion (Q14–Q16)', '',
        'TW is useful for fast indicative pricing. Here its approximation error is measurable once Monte Carlo variance is reduced. Monte Carlo precision and fixing-grid effects are distinct sources of error; a narrow confidence interval does not validate TW or a different fixing convention.', '',
        'Put–call parity gives a known discounted arithmetic-mean control and an alternative estimator through the opposite option. Switching to the opposite geometric-controlled payoff when the target is in the money helps avoid unnecessary payoff variance. The switch uses theoretical moneyness, not a favorable realized standard error. A two-control regression is also reported; it is not guaranteed to outperform every alternative for a finite pilot.', '',
        'No claim is made about market calibration, hedging, dividends, transaction costs, or a model beyond risk-neutral Black–Scholes. The plots use common paths across strikes, common random numbers across volatility, and separate simulations for different fixing grids. Bands are pointwise, not simultaneous, and estimates across a curve are correlated.', '']
    Path('docs/RESULTS.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
