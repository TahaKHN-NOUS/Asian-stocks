# Mathematical notes — Q1 to Q16

The default study chooses a **call**. Pricing functions also support puts.
All rates and volatilities are annual, T is in years, and prices use S0 = 1
unless supplied otherwise. Let $\epsilon=1$ for a call and −1 for a put.

## Q1. Risk-neutral solution

For $dS_t=rS_tdt+\sigma S_tdW_t$, applying Itô's formula to $\log S_t$ gives

$$
S_t=S_0\exp\left[(r-\sigma^2/2)t+\sigma W_t\right].
$$

Independent increments are $W_{t_i}-W_{t_{i-1}}=\sqrt{\Delta t}Z_i$.
Box–Muller transforms independent uniforms into independent standard normals:

$$
Z_1=\sqrt{-2\log U_1}\cos(2\pi U_2),\qquad
Z_2=\sqrt{-2\log U_1}\sin(2\pi U_2).
$$

Both outputs are used. The implementation obtains $U_1=1-U$ from the
computer's [0,1) generator, avoiding log(0) without clipping normal tails.
The GBM values at the fixing dates are exact in distribution, up to numerical
arithmetic and the pseudorandom generator; no Euler approximation is used.

## Q2. An averaging period that has already started

If $t_0<0$, the observed historical average is $A_{past}$ and the future
continuous average is $A_f=T^{-1}\int_0^T S_tdt$. Then

$$
A=\frac{-t_0A_{past}+TA_f}{T-t_0},\quad
w=\frac{T}{T-t_0},\quad
K'=\frac{K(T-t_0)+t_0A_{past}}{T}.
$$

Thus $(\epsilon(A-K))^+=w(\epsilon(A_f-K'))^+$ for both calls and puts.
The seasoned price is $w$ times the corresponding future-average price at
strike $K'$. The effective strike may be nonpositive; those payoffs are handled
without taking a logarithm of K. This is a **continuous-duration** weighting
rule. A contract with historical discrete fixings instead needs fixing-count
weights; the duration rule must not be applied blindly to that case.

## Q3–Q4. Arithmetic moments and TW

For $A_N=N^{-1}\sum_{i=1}^N S_{t_i}$ with $t_i=iT/N$:

$$
m=E[A_N]=\frac{S_0}{N}\sum_i e^{rt_i},
$$

$$
v=\frac{S_0^2}{N^2}\sum_{i,j}
e^{r(t_i+t_j)}\left(e^{\sigma^2\min(t_i,t_j)}-1\right).
$$

The implementation evaluates this covariance sum in O(N) by accumulating
prior-index terms; it does not subtract two nearly equal raw second moments.
`expm1` preserves the small-volatility limit. The brief's normalized raw
moments are $M_1=m/S_0$ and $M_2=(m^2+v)/S_0^2$.

For the continuous average, with nonsingular denominators:

$$
M_1=\frac{e^{rT}-1}{rT},
$$

$$
M_2=\frac{2e^{(2r+\sigma^2)T}}{(r+\sigma^2)(2r+\sigma^2)T^2}
+\frac{2}{rT^2}\left(\frac1{2r+\sigma^2}-\frac{e^{rT}}{r+\sigma^2}\right).
$$

This printed expression has removable singularities and cancellation near
zero rates/volatility. Rather than dropping cross terms, continuous moments
are evaluated through equivalent stable expressions:

$$
m=S_0\operatorname{exprel}(rT),\qquad
v=2S_0^2\int_0^1\int_0^u
 e^{rT(u+z)}\operatorname{expm1}(\sigma^2Tz)\,dz\,du.
$$

Here $\operatorname{exprel}(x)=(e^x-1)/x$ with value 1 at zero. The variance
integral is computed by deterministic 32×32 Gauss–Legendre quadrature after
mapping the triangle to a square. It is not Monte Carlo. Agreement with the
assignment formula, the zero-rate limit, and the discrete continuous limit
is tested. The quadrature error is not part of the MC confidence interval;
for the studied parameter range it is negligible at the reported precision.

TW matches the first two arithmetic moments to a lognormal distribution:

$$
s_A^2=\log(1+v/m^2),\qquad \log A_{TW}\sim
N(\log m-s_A^2/2,s_A^2).
$$

For positive strike and variance,

$$
d_1=\frac{\log(m/K)+s_A^2/2}{s_A},\qquad d_2=d_1-s_A,
$$

$$
C_{TW}=e^{-rT}[m\Phi(d_1)-K\Phi(d_2)],\qquad
P_{TW}=e^{-rT}[K\Phi(-d_2)-m\Phi(-d_1)].
$$

If $T>0$, the equivalent synthetic parameters are
$r_A=\log(m/S_0)/T$ and $\sigma_A^2=s_A^2/T$.
**Discounting remains at r.** A standard Black–Scholes function discounted
at $r_A$ must be multiplied by $e^{(r_A-r)T}$; omitting that factor changes
the price. Zero variance, zero maturity, and nonpositive effective strikes
are evaluated directly by their deterministic or linear payoff identities.

## Q5–Q7. Geometric control

Define $G=\exp(N^{-1}\sum_i\log S_{t_i})$. Joint Gaussianity gives

$$
\log G\sim N(m_G,v_G),\qquad
m_G=\log S_0+(r-\sigma^2/2)T\frac{N+1}{2N},
$$

$$
v_G=\sigma^2T\frac{(N+1)(2N+1)}{6N^2}.
$$

The covariance identity behind the second formula is
$\operatorname{Cov}(W_s,W_t)=\min(s,t)$. In the brief's notation,
$\sigma_E^2=v_G/T$ and $r_E=(m_G-\log S_0)/T+\sigma_E^2/2$.
The exact geometric payoff expectation uses mean $E[G]=e^{m_G+v_G/2}$,
log variance $v_G$, and the same **true discount factor** $e^{-rT}$.

Let $X=e^{-rT}(\epsilon(A_N-K))^+$ and
$Y=e^{-rT}(\epsilon(G-K))^+$, with exact price $\mu_Y=E[Y]$.
On a pilot sample independent of the pricing paths, fit

$$
\widehat\beta=\frac{\widehat{\operatorname{Cov}}(X,Y)}
{\widehat{\operatorname{Var}}(Y)}.
$$

On M new pricing paths, use $Z_j=X_j-\widehat\beta(Y_j-\mu_Y)$.
Conditional on the pilot, $E[Z_j]=E[X]$ for any fitted coefficient.
Degenerate controls receive coefficient zero. Independent pilot fitting
avoids the small finite-sample bias from fitting and pricing on the same batch.

The accurate SciPy normal CDF is used for control expectations. The brief's
Abramowitz–Stegun approximation is also implemented and its stated maximum
error is tested, but its approximation error is not injected into the exact
control price at tight MC tolerances.

## Q8–Q10. Precision and parameter sweeps

For independent main-path adjusted payoffs $Z_j$:

$$
\widehat C=\overline Z,\quad
\widehat{SE}=s_Z/\sqrt M,\quad
CI_{90}=\overline Z\pm1.6448536269514722\,\widehat{SE}.
$$

The sample standard deviation uses divisor M−1. Intervals are asymptotic and
pointwise, conditional on the independent pilot. Convergence plots reuse
nested prefixes with a fixed pilot coefficient. Strike curves reuse paths.
Volatility scenarios use common random numbers. Consequently different
points on a graph are correlated; the shading is not a simultaneous band.

The full study fixes M = 200,000 and a 10,000-path pilot. Its reported precision
criteria are an ATM halfwidth at most 1e−5 and maximum halfwidth at most 2e−5
on the sampled strike grid, in S0 = 1 units. This is absolute, not uniform
relative precision. The grid includes K = 0 and sigma = 0; no artificial small
positive substitute is used. Rare-event regimes need care: no observed
payoff can produce SE = 0 even though the true price is positive.

## Q11–Q14. Fixing conventions, timing, and conclusion

At T = 0.5 the requested steps yield N = 126, 26, 6. Every grid ends exactly
at T. A step that does not divide the maturity is rejected rather than rounded
or truncated silently. Continuous TW and discrete TW price different
averaging conventions; their difference is not MC simulation error.

MC–TW bands shift the MC interval by the deterministic TW value. Timing uses
median end-to-end geometric-control MC prices, including the pilot, and
median repeated TW evaluations, excluding imports, plots, and file output.
The saved timings state their path counts, which differ from the full-curve
path count. Measured time ratios are not universal algorithmic constants.

The conclusions for the executed parameters are in `RESULTS.md`.

## Q15–Q16. Parity and further controls

The payoff identity $(A-K)^+-(K-A)^+=A-K$ gives

$$
C-P=e^{-rT}(E[A]-K).
$$

This provides a second control $Y_2=e^{-rT}A$, with known expectation
$e^{-rT}m$. Joint regression on $(Y,Y_2)$ gives

$$
\widehat C_{2CV}=\overline X-widehat{\boldsymbol\beta}^{\,T}
(\overline{\boldsymbol Y}-E[\boldsymbol Y]).
$$

Coefficients use standardized pilot controls and a rank-aware least-squares
solve; variance-zero columns are excluded. Finite-pilot estimation means
adding a control is not guaranteed to improve every realized standard error.

Alternatively, estimate the opposite option with its geometric control:

$$
\widehat C_{via\,P}=\widehat P_{geo}+e^{-rT}(m-K),\qquad
\widehat P_{via\,C}=\widehat C_{geo}-e^{-rT}(m-K).
$$

The known parity constant adds no variance. The moneyness ratio **K/m** is
the discriminant: an in-the-money target can be priced through the smaller,
out-of-the-money opposite payoff. The implemented switch uses opposite-side
pricing if K < m for a call or K > m for a put, otherwise direct geometric
control. It does not select the smaller observed standard error after looking
at the pricing sample. Both unswitched alternatives are reported as well.

An unobserved rare opposite payoff can produce an apparently zero interval;
only support-based cases such as a call with K <= 0 are exactly linear.
The full result tables record positive target and opposite-payoff counts.
