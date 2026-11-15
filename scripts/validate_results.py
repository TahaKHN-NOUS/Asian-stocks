"""Independent analytic and sample-statistic checks; no pricing-package imports."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri


def rows(path):
    with open(path,newline='') as file:return list(csv.DictReader(file))


def reference_price(mean,variance_log,strike,rate,T):
    if strike<=0:return math.exp(-rate*T)*(mean-strike)
    if variance_log==0:return math.exp(-rate*T)*max(mean-strike,0)
    d1=(math.log(mean/strike)+variance_log/2)/math.sqrt(variance_log)
    return math.exp(-rate*T)*(mean*ndtr(d1)-strike*ndtr(d1-math.sqrt(variance_log)))


def moments(parameters,n):
    s,r,sigma,T=[parameters[k] for k in ('spot','rate','volatility','maturity')]
    t=T*np.arange(1,n+1)/n
    forward=s*np.exp(r*t)
    cov=np.outer(forward,forward)*np.expm1(sigma**2*np.minimum.outer(t,t))
    return forward.mean(),cov.mean()


def check_close(actual,expected,tolerance=2e-11):
    if not math.isclose(float(actual),float(expected),rel_tol=1e-8,abs_tol=tolerance):
        raise AssertionError((actual,expected))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='?',default='results/full')
    args=parser.parse_args();directory=Path(args.directory)
    summary=json.loads((directory/'summary.json').read_text())
    parameters=summary['parameters'];n=parameters['fixings'];T=parameters['maturity'];r=parameters['rate']
    sigma=parameters['volatility'];s=parameters['spot'];discount=math.exp(-r*T)
    mean,var=moments(parameters,n)
    times=T*np.arange(1,n+1)/n
    mlog=math.log(s)+(r-sigma**2/2)*times.mean()
    vlog=sigma**2*np.minimum.outer(times,times).mean()
    geometric_mean=math.exp(mlog+vlog/2)
    samples=np.load(directory/'baseline_samples.npz')
    a,g=samples['main_arithmetic'],samples['main_geometric']
    pa,pg=samples['pilot_arithmetic'],samples['pilot_geometric']
    assert len(a)==summary['main_paths'] and len(pa)==summary['pilot_paths']
    assert np.all(a>=g-1e-14) and np.all(pa>=pg-1e-14)
    q90=float(ndtri(.95))
    strike_rows=rows(directory/'q9_strike.csv')
    for row in strike_rows:
        k=float(row['strike'])
        target=discount*np.maximum(a-k,0)
        ptarget=discount*np.maximum(pa-k,0)
        controls=np.column_stack((discount*np.maximum(g-k,0),discount*a))
        pcontrols=np.column_stack((discount*np.maximum(pg-k,0),discount*pa))
        expected=np.array([reference_price(geometric_mean,vlog,k,r,T),discount*mean])
        beta=np.array([float(row['geometric_beta']),0.])
        centered=pcontrols-pcontrols.mean(axis=0)
        if np.std(pcontrols[:,0])>1e-14:
            independently_fit=np.cov(ptarget,pcontrols[:,0],ddof=1)[0,1]/np.var(pcontrols[:,0],ddof=1)
            check_close(beta[0],independently_fit)
        direct=target-beta[0]*(controls[:,0]-expected[0])
        both_beta=np.array([float(row['combined_beta_geometric']),float(row['combined_beta_mean'])])
        residual=ptarget-centered@both_beta
        assert np.max(np.abs(centered.T@(residual-residual.mean())/len(pa)))<1e-10
        combined=target-(controls-expected)@both_beta
        put=discount*np.maximum(k-a,0);pput=discount*np.maximum(k-pa,0)
        geo_put=discount*np.maximum(k-g,0);pgeo_put=discount*np.maximum(k-pg,0)
        beta_put=0.
        if np.std(pgeo_put)>1e-14:
            beta_put=np.cov(pput,pgeo_put,ddof=1)[0,1]/np.var(pgeo_put,ddof=1)
        expected_put=expected[0]-discount*(geometric_mean-k)
        via=put-beta_put*(geo_put-expected_put)+discount*(mean-k)
        for name,values in (('plain',target),('geometric',direct),('combined',combined),('via_parity',via)):
            check_close(row[name],values.mean())
            se=0. if np.ptp(values)==0 else values.std(ddof=1)/math.sqrt(len(values))
            check_close(row[name+'_se'],se)
            check_close(row[name+'_halfwidth90'],q90*se)
        chosen='via_parity' if k<mean else 'geometric'
        check_close(row['parity_switch'],row[chosen]);check_close(row['parity_switch_se'],row[chosen+'_se'])
        check_close(row['tw'],reference_price(mean,math.log1p(var/mean**2),k,r,T))
        check_close(row['gap'],float(row['geometric'])-float(row['tw']))
        check_close(row['gap_low90'],float(row['gap'])-float(row['geometric_halfwidth90']))
        check_close(row['gap_high90'],float(row['gap'])+float(row['geometric_halfwidth90']))
    baseline=next(row for row in strike_rows if float(row['strike'])==1.)
    for key,value in summary['baseline'].items():check_close(baseline[key],value)
    check_close(summary['geometric_variance_reduction'],(float(baseline['plain_se'])/float(baseline['geometric_se']))**2)
    for row in rows(directory/'q8_convergence.csv'):
        size=int(row['paths']);target=discount*np.maximum(a[:size]-1,0)
        if row['method']=='geometric':
            target-=float(baseline['geometric_beta'])*(discount*np.maximum(g[:size]-1,0)-reference_price(geometric_mean,vlog,1.,r,T))
        check_close(row['price'],target.mean())
        check_close(row['standard_error'],target.std(ddof=1)/math.sqrt(size))
        check_close(row['ci_low'],float(row['price'])-q90*float(row['standard_error']))
        check_close(row['ci_high'],float(row['price'])+q90*float(row['standard_error']))
    for filename in ('q10_volatility.csv','q12_gaps.csv'):
        for row in rows(directory/filename):
            params=dict(parameters,volatility=float(row['volatility']))
            m,v=moments(params,int(row['fixings']))
            check_close(row['tw'],reference_price(m,math.log1p(v/m**2),float(row['strike']),r,T))
            check_close(row['geometric_halfwidth90'],q90*float(row['geometric_se']))
    for row in rows(directory/'q11_fixings.csv'):
        if row['grid']=='continuous':
            m=s*math.expm1(r*T)/(r*T)
            second=s*s*(2*math.exp((2*r+sigma*sigma)*T)/((r+sigma*sigma)*(2*r+sigma*sigma)*T*T)
                +2/(r*T*T)*(1/(2*r+sigma*sigma)-math.exp(r*T)/(r+sigma*sigma)))
            v=second-m*m
        else:
            m,v=moments(parameters,int(row['fixings']))
        check_close(row['tw'],reference_price(m,math.log1p(v/m**2),float(row['strike']),r,T),5e-9)
    parity=rows(directory/'q15_parity.csv')[0]
    values=discount*(a-1)
    check_close(parity['theoretical'],discount*(mean-1))
    check_close(parity['paired_estimate'],values.mean())
    check_close(parity['paired_standard_error'],values.std(ddof=1)/math.sqrt(len(values)))
    assert float(parity['max_pathwise_identity_error'])<1e-14
    print('PASS: independent moments and discounting, baseline samples, pilot fits, nested convergence, confidence intervals, TW curves, and paired parity reconcile.')


if __name__=='__main__':main()
