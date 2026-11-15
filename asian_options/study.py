"""Reproduce the numerical questions Q8-Q16 with fixed parameters and seeds."""
import csv
import json
import math
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy

from .monte_carlo import (adjusted_payoffs, estimate_from_samples, fit_controls,
                          payoff, sample_pair, simulate_path, summarize)
from .pricing import arithmetic_moments, asian_parity, geometric_price, seasoned_terms, tw_price

DEFAULTS = dict(spot=1.0, rate=0.01, volatility=0.3, maturity=0.5, fixings=126)


def save_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(pilot, main, strike, parameters):
    estimates, coefficients = estimate_from_samples(pilot, main, strike, parameters)
    row = dict(strike=float(strike), volatility=parameters['volatility'], fixings=parameters['fixings'],
               tw=tw_price(strike, **parameters))
    for name, value in estimates.items():
        row[name] = value.price
        row[name+'_se'] = value.standard_error
        row[name+'_halfwidth90'] = (value.ci_high-value.ci_low)/2
    row['positive_payoffs'] = estimates['plain'].positive_payoffs
    row['opposite_positive_payoffs'] = len(main[0])-int(np.count_nonzero(main[0]>=strike))
    row['positive_geometric_payoffs'] = int(np.count_nonzero(main[1]>strike))
    row['geometric_beta'] = float(coefficients['geometric'][0])
    row['combined_beta_geometric'] = float(coefficients['combined'][0])
    row['combined_beta_mean'] = float(coefficients['combined'][1])
    row['gap'] = row['geometric']-row['tw']
    row['gap_low90'] = row['gap']-row['geometric_halfwidth90']
    row['gap_high90'] = row['gap']+row['geometric_halfwidth90']
    row['paths'] = len(main[0])
    return row


def benchmark(output, paths, pilot_paths, repeats):
    rows = []
    for count in (126, 26, 6):
        parameters = dict(DEFAULTS, fixings=count)
        times_mc, times_tw = [], []
        tw_price(**parameters)  # exclude first-call setup
        for rep in range(repeats):
            start = perf_counter()
            pilot, main = sample_pair(paths, pilot_paths, 600+count+rep, **parameters)
            beta = fit_controls(pilot, 1.0, parameters)['geometric']
            summarize(adjusted_payoffs(main, 1.0, parameters, beta))
            times_mc.append(perf_counter()-start)
            start = perf_counter()
            for _ in range(100):
                tw_price(**parameters)
            times_tw.append((perf_counter()-start)/100)
        rows.append(dict(fixings=count, step=0.5/count, main_paths=paths, pilot_paths=pilot_paths,
                         repeats=repeats, mc_seconds=median(times_mc), tw_seconds=median(times_tw),
                         speed_ratio=median(times_mc)/median(times_tw)))
    save_csv(output/'q13_timing.csv', rows)
    return rows


def run_study(output='results/full', quick=False, paths=None, pilot_paths=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = paths if paths is not None else (10000 if quick else 200000)
    pilot_paths = pilot_paths if pilot_paths is not None else (2000 if quick else 10000)
    if paths < 1000 or pilot_paths < 100:
        raise ValueError('Study needs >=1000 main paths and >=100 pilot paths.')
    started = perf_counter()
    parameters = DEFAULTS.copy()
    illustrative = [simulate_path(np.random.default_rng(44+i), **parameters) for i in range(3)]
    trajectory_rows = []
    for j in range(parameters['fixings']+1):
        row = {'time':float(illustrative[0][0][j])}
        for i,(_,brownian,prices) in enumerate(illustrative,1):
            row['brownian_'+str(i)] = float(brownian[j]);row['spot_'+str(i)] = float(prices[j])
        trajectory_rows.append(row)
    save_csv(output/'q5_paths.csv', trajectory_rows)
    pilot, main = sample_pair(paths, pilot_paths, 42, **parameters)
    np.savez_compressed(output/'baseline_samples.npz', pilot_arithmetic=pilot[0], pilot_geometric=pilot[1],
                        main_arithmetic=main[0], main_geometric=main[1])
    baseline = comparison(pilot, main, 1.0, parameters)
    coefficients = fit_controls(pilot, 1.0, parameters)
    counts = sorted(set(min(n, paths) for n in (1000,2000,5000,10000,20000,50000,100000,paths)))
    convergence = []
    for n in counts:
        for name in ('plain', 'geometric'):
            estimate = summarize(adjusted_payoffs(tuple(x[:n] for x in main), 1., parameters, coefficients[name]))
            convergence.append(dict(method=name, **estimate.to_dict(), tw=baseline['tw']))
    save_csv(output/'q8_convergence.csv', convergence)
    strikes = np.linspace(0, 2, 21 if quick else 81)
    strike_rows = [comparison(pilot, main, k, parameters) for k in strikes]
    save_csv(output/'q9_strike.csv', strike_rows)
    print('Q8-Q9: convergence and strike sweep completed.', flush=True)
    volatility_rows = []
    for volatility in np.linspace(0, .8, 9 if quick else 17):
        varied = dict(parameters, volatility=float(volatility))
        vp, vm = sample_pair(paths, pilot_paths, 43, **varied)
        volatility_rows.append(comparison(vp, vm, 1., varied))
    save_csv(output/'q10_volatility.csv', volatility_rows)
    print('Q10: volatility sweep completed.', flush=True)
    fixing_rows = []
    gap_rows = list(strike_rows)
    for count, label in ((None,'continuous'), (126,'daily'), (26,'weekly'), (6,'monthly')):
        varied = dict(parameters, fixings=count)
        fixing_rows += [dict(strike=float(k), grid=label, fixings='' if count is None else count,
                             tw=tw_price(k, **varied)) for k in strikes]
        if count in (26,6):
            fp, fm = sample_pair(paths, pilot_paths, 200+count, **varied)
            gap_rows += [comparison(fp, fm, k, varied) for k in strikes]
    save_csv(output/'q11_fixings.csv', fixing_rows)
    save_csv(output/'q12_gaps.csv', gap_rows)
    print('Q11-Q12: fixing-grid comparisons completed.', flush=True)
    timing = benchmark(output, min(paths, 50000), min(pilot_paths,10000), 2 if quick else 3)
    call = payoff(main[0], 1., rate=.01, maturity=.5, kind='call')
    put = payoff(main[0], 1., rate=.01, maturity=.5, kind='put')
    paired = summarize(call-put)
    parity = asian_parity(**parameters)
    residual = call-put-np.exp(-.01*.5)*(main[0]-1)
    save_csv(output/'q15_parity.csv', [dict(theoretical=parity, paired_estimate=paired.price,
        paired_standard_error=paired.standard_error, ci_low90=paired.ci_low, ci_high90=paired.ci_high,
        max_pathwise_identity_error=float(np.max(np.abs(residual))))])
    save_csv(output/'q16_controls.csv', strike_rows)
    weight, adjusted_strike = seasoned_terms(1., .5, -.25, 1.1)
    variance_reduction = (baseline['plain_se']/baseline['geometric_se'])**2
    summary = dict(parameters=parameters, main_paths=paths, pilot_paths=pilot_paths, seed=42, confidence=.90,
        mode='quick' if quick else 'full', baseline=baseline,
        tw_continuous=tw_price(fixings=None), geometric_exact=geometric_price(),
        geometric_variance_reduction=variance_reduction,
        precision_criterion='ATM 90% halfwidth <= 1e-5; maximum sampled strike-grid halfwidth <= 2e-5 (S0=1)',
        precision_target=1e-5, strike_grid_precision_target=2e-5,
        maximum_strike_halfwidth90=max(row['geometric_halfwidth90'] for row in strike_rows),
        rare_event_strike_points=sum(row['positive_payoffs']<30 for row in strike_rows),
        precision_achieved=bool(baseline['geometric_halfwidth90']<=1e-5 and max(row['geometric_halfwidth90'] for row in strike_rows)<=2e-5),
        seasoned_example=dict(start=-.25,past_average=1.1,weight=weight,adjusted_strike=adjusted_strike,
                              price=weight*tw_price(adjusted_strike,fixings=None)),
        timing=timing, elapsed_seconds=perf_counter()-started)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                     bit_generator='PCG64', normal_transform='Box-Muller, both outputs, uniform draws only',
                     batch_size=4096, pilot_stream='SeedSequence(seed).spawn(2)[0]',
                     main_stream='SeedSequence(seed).spawn(2)[1]',
                     study_seeds=dict(baseline=42,volatility=43,weekly=226,monthly=206,illustrative_paths=[44,45,46]),
                     continuous_moment_quadrature_order=32)
    (output/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    from .plots import make_figures
    make_figures(output)
    print(json.dumps({k:summary[k] for k in ('main_paths','pilot_paths','geometric_variance_reduction','precision_achieved','elapsed_seconds')},indent=2))
    return summary
