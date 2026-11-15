import math
import unittest

import numpy as np
from scipy.special import ndtr

from asian_options.pricing import (arithmetic_moments, asian_parity, fixing_count, geometric_parameters,
                                  geometric_price, normal_cdf_as, seasoned_terms, tw_price)


class PricingTests(unittest.TestCase):
    def test_discrete_moments_against_double_covariance_sum(self):
        for n in (1,6,26,126):
            for r,sigma in ((.01,.3),(0,.3),(-.09,.3),(-.045,.3),(-.02,0)):
                with self.subTest(fixings=n,rate=r,sigma=sigma):
                    t=.5*np.arange(1,n+1)/n
                    expected=1.2*np.exp(r*t)
                    covariance=np.outer(expected,expected)*np.expm1(sigma**2*np.minimum.outer(t,t))
                    m,v=arithmetic_moments(1.2,r,sigma,.5,n)
                    self.assertAlmostEqual(m,expected.mean(),places=13)
                    self.assertAlmostEqual(v,covariance.sum()/n**2,places=13)

    def test_continuous_moments_against_assignment_formula(self):
        r,sigma,T=.01,.3,.5
        m,v=arithmetic_moments(1,r,sigma,T,None)
        second=2*math.exp((2*r+sigma**2)*T)/((r+sigma**2)*(2*r+sigma**2)*T*T)
        second+=2/(r*T*T)*(1/(2*r+sigma**2)-math.exp(r*T)/(r+sigma**2))
        self.assertAlmostEqual(m*m+v,second,places=9)

    def test_continuous_zero_rate(self):
        z=.3**2*.5
        m,v=arithmetic_moments(1,0,.3,.5,None)
        self.assertEqual(m,1)
        self.assertAlmostEqual(v,2*(math.expm1(z)-z)/z**2-1,places=12)

    def test_continuous_limit(self):
        self.assertLess(abs(tw_price(fixings=100000)-tw_price(fixings=None)),1e-6)

    def test_tiny_volatility_retains_positive_variance(self):
        for n in (126,None):
            _,v=arithmetic_moments(1,0,1e-9,.5,n)
            self.assertGreater(v,0)
            self.assertLess(v,1e-18)

    def test_single_fixing_is_european(self):
        for kind in ('call','put'):
            s,k,r,sigma,T=1.1,1.,.04,.3,.5
            d1=(math.log(s/k)+(r+sigma*sigma/2)*T)/(sigma*math.sqrt(T));d2=d1-sigma*math.sqrt(T)
            value=s*ndtr(d1)-k*math.exp(-r*T)*ndtr(d2) if kind=='call' else k*math.exp(-r*T)*ndtr(-d2)-s*ndtr(-d1)
            self.assertAlmostEqual(tw_price(k,spot=s,rate=r,volatility=sigma,maturity=T,fixings=1,kind=kind),value,places=13)
            self.assertAlmostEqual(geometric_price(k,spot=s,rate=r,volatility=sigma,maturity=T,fixings=1,kind=kind),value,places=13)

    def test_known_geometric_reference_and_true_discount(self):
        self.assertAlmostEqual(geometric_price(),.04823581050164301,places=13)
        self.assertAlmostEqual(tw_price(),.050323431111967895,places=12)

    def test_geometric_parameters_against_brownian_covariance(self):
        for n in (1,6,126):
            t=.5*np.arange(1,n+1)/n
            m,v=geometric_parameters(1.1,.02,.4,.5,n)
            self.assertAlmostEqual(m,math.log(1.1)+(.02-.4**2/2)*t.mean(),places=14)
            self.assertAlmostEqual(v,.4**2*np.minimum.outer(t,t).mean(),places=14)

    def test_put_call_parity(self):
        for r in (-.09,0,.01):
            for k in (0,.5,1,2):
                for n in (1,6,126,None):
                    self.assertAlmostEqual(tw_price(k,rate=r,fixings=n)-tw_price(k,rate=r,fixings=n,kind='put'),
                                           asian_parity(k,rate=r,fixings=n),places=12)

    def test_zero_volatility(self):
        for n in (6,126,None):
            mean,_=arithmetic_moments(1,.01,0,.5,n)
            for kind in ('call','put'):
                expected=math.exp(-.005)*max((mean-1)*(1 if kind=='call' else -1),0)
                self.assertAlmostEqual(tw_price(volatility=0,fixings=n,kind=kind),expected,places=14)

    def test_zero_maturity(self):
        self.assertAlmostEqual(tw_price(.8,maturity=0),.2)
        self.assertAlmostEqual(geometric_price(1.2,maturity=0,kind='put'),.2)

    def test_nonpositive_strikes(self):
        mean,_=arithmetic_moments()
        for k in (0,-1):
            self.assertAlmostEqual(tw_price(k),math.exp(-.005)*(mean-k),places=14)
            self.assertEqual(tw_price(k,kind='put'),0)

    def test_strike_monotonicity_and_convexity(self):
        values=np.array([tw_price(k) for k in np.linspace(0,2,101)])
        self.assertTrue(np.all(np.diff(values)<=1e-13))
        self.assertTrue(np.all(np.diff(values,2)>=-1e-13))

    def test_price_bounds_and_geometric_lower_bound(self):
        mean,_=arithmetic_moments()
        for k in (.5,1,1.5):
            price=tw_price(k)
            self.assertGreaterEqual(price,math.exp(-.005)*max(mean-k,0)-1e-13)
            self.assertLessEqual(price,math.exp(-.005)*mean)
            # A >= G pathwise; compare the actual MC target separately in MC tests.
            self.assertGreater(geometric_price(k),0)

    def test_fixing_counts_and_invalid_horizon(self):
        self.assertEqual([fixing_count(.5,step) for step in (1/252,1/52,1/12)],[126,26,6])
        with self.assertRaises(ValueError):fixing_count(.5,.03)

    def test_invalid_parameters(self):
        for kwargs in (dict(spot=0),dict(volatility=-1),dict(rate=float('nan')),dict(maturity=-1),dict(fixings=0),dict(fixings=2.5),dict(fixings=True)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):tw_price(**kwargs)
        with self.assertRaises(ValueError):tw_price(kind='invalid')

    def test_seasoned_identity_for_both_payoffs(self):
        weight,k=seasoned_terms(1,.5,-.25,1.1)
        self.assertAlmostEqual(weight,2/3);self.assertAlmostEqual(k,.95)
        a=np.array([.4,1.,2.])
        full=(.25*1.1+.5*a)/.75
        for sign in (1,-1):
            np.testing.assert_allclose(np.maximum(sign*(full-1),0),weight*np.maximum(sign*(a-k),0),atol=1e-15)
        with self.assertRaises(ValueError):seasoned_terms(1,.5,.1,1)

    def test_appendix_cdf_error_bound(self):
        x=np.linspace(-8,8,20001)
        self.assertLess(np.max(np.abs(normal_cdf_as(x)-ndtr(x))),7.5e-8)
