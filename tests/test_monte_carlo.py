import math
import unittest

import numpy as np

from asian_options.monte_carlo import (adjusted_payoffs, box_muller, estimate_from_samples,
    fit_controls, payoff, price_mc, sample_pair, simulate_averages, simulate_path, summarize)
from asian_options.pricing import arithmetic_moments, geometric_parameters

PARAMETERS=dict(spot=1.,rate=.01,volatility=.3,maturity=.5,fixings=126)


class UniformOnly:
    def __init__(self,seed):self.rng=np.random.default_rng(seed)
    def random(self,size):return self.rng.random(size)


class MonteCarloTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot,cls.main=sample_pair(40000,5000,108,**PARAMETERS)

    def test_box_muller_moments_and_odd_count(self):
        z=box_muller(100001,UniformOnly(11))
        self.assertEqual(len(z),100001)
        self.assertLess(abs(z.mean()),.015)
        self.assertLess(abs(z.var()-1),.02)

    def test_box_muller_zero_uniform_is_safe(self):
        class ZeroUniform:
            def random(self,size):return np.zeros(size)
        self.assertTrue(np.all(np.isfinite(box_muller(7,ZeroUniform()))))

    def test_explicit_gbm_path_and_time_zero(self):
        t,w,s=simulate_path(UniformOnly(9),spot=2.,rate=-.02,volatility=.5,maturity=.5,fixings=6)
        self.assertEqual(t[0],0);self.assertEqual(w[0],0);self.assertEqual(s[0],2)
        self.assertEqual(t[-1],.5)
        np.testing.assert_allclose(s,2*np.exp((-.02-.5**2/2)*t+.5*w),atol=1e-14)

    def test_uses_only_uniform_generator(self):
        a,g=simulate_averages(100,UniformOnly(3),**PARAMETERS)
        self.assertTrue(np.all(a>=g-1e-14))

    def test_batch_size_does_not_change_paths(self):
        p=dict(PARAMETERS,fixings=7)
        a=simulate_averages(103,np.random.default_rng(33),batch_size=10,**p)
        b=simulate_averages(103,np.random.default_rng(33),batch_size=64,**p)
        np.testing.assert_allclose(a,b,rtol=1e-14,atol=1e-14)

    def test_nested_path_prefixes(self):
        a=simulate_averages(100,np.random.default_rng(11),**PARAMETERS)
        b=simulate_averages(500,np.random.default_rng(11),**PARAMETERS)
        np.testing.assert_allclose(a,tuple(x[:100] for x in b),rtol=1e-14)

    def test_geometric_distribution(self):
        logs=np.log(self.main[1]);m,v=geometric_parameters(**PARAMETERS)
        self.assertLess(abs(logs.mean()-m),6*math.sqrt(v/len(logs)))
        self.assertLess(abs(logs.var(ddof=1)-v),6*v*math.sqrt(2/(len(logs)-1)))

    def test_arithmetic_mean_and_variance(self):
        m,v=arithmetic_moments(**PARAMETERS)
        self.assertLess(abs(self.main[0].mean()-m),6*math.sqrt(v/len(self.main[0])))
        self.assertLess(abs(self.main[0].var(ddof=1)/v-1),.06)

    def test_payoff_parity_pathwise(self):
        a=self.main[0]
        c=payoff(a,1);p=payoff(a,1,kind='put')
        np.testing.assert_allclose(c-p,math.exp(-.005)*(a-1),atol=1e-15)

    def test_independent_pilot_coefficients(self):
        _,first=estimate_from_samples(self.pilot,self.main,1.,PARAMETERS)
        altered=tuple(x*1.1 for x in self.main)
        _,second=estimate_from_samples(self.pilot,altered,1.,PARAMETERS)
        for name in first:np.testing.assert_array_equal(first[name],second[name])

    def test_uniform_stream_reproducibility_and_separation(self):
        first=sample_pair(100,100,45,**PARAMETERS)
        second=sample_pair(100,100,45,**PARAMETERS)
        np.testing.assert_array_equal(first,second)
        self.assertFalse(np.array_equal(first[0][0],first[1][0]))

    def test_geometric_control_reduces_variance(self):
        result,_=estimate_from_samples(self.pilot,self.main,1.,PARAMETERS)
        self.assertGreater((result['plain'].standard_error/result['geometric'].standard_error)**2,100)
        self.assertLess(abs(result['plain'].price-result['geometric'].price),5*result['plain'].standard_error)

    def test_zero_strike_parity_is_exact(self):
        result,_=estimate_from_samples(self.pilot,self.main,0.,PARAMETERS)
        m,_=arithmetic_moments(**PARAMETERS)
        self.assertAlmostEqual(result['parity_switch'].price,math.exp(-.005)*m,places=13)
        self.assertEqual(result['parity_switch'].standard_error,0)
        self.assertLess(result['combined'].standard_error,1e-12)

    def test_deterministic_zero_volatility(self):
        result=price_mc(volatility=0,paths=100,pilot_paths=50)
        self.assertEqual(result['plain'].standard_error,0)
        self.assertTrue(all(math.isfinite(x.price) for x in result.values()))

    def test_parity_switch_uses_known_moneyness(self):
        low,_=estimate_from_samples(self.pilot,self.main,.8,PARAMETERS)
        high,_=estimate_from_samples(self.pilot,self.main,1.2,PARAMETERS)
        self.assertEqual(low['parity_switch'],low['via_parity'])
        self.assertEqual(high['parity_switch'],high['geometric'])

    def test_confidence_interval_is_90_percent(self):
        x=np.array([0.,1.,2.,3.]);result=summarize(x)
        self.assertAlmostEqual((result.ci_high-result.price)/result.standard_error,1.6448536269514722)
        self.assertAlmostEqual(result.standard_error,x.std(ddof=1)/2)

    def test_invalid_simulation_arguments(self):
        with self.assertRaises(ValueError):simulate_averages(1,np.random.default_rng(1))
        with self.assertRaises(ValueError):simulate_averages(10,np.random.default_rng(1),batch_size=0)
        with self.assertRaises(ValueError):sample_pair(100,1,1,**PARAMETERS)
        with self.assertRaises(ValueError):summarize(np.arange(10),confidence=1)
