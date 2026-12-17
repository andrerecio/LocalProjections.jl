# Tutorial 3: Inference and Plotting

This tutorial covers robust variance estimation and IRF visualization.

## Setup

```@example infer
using LocalProjections, DataFrames, Random
using StatsModels: @formula
using CovarianceMatrices: HC1, HC3, Bartlett, Parzen, NeweyWest, EWC
Random.seed!(456)

n = 200
df = DataFrame(
    y = cumsum(randn(n)),
    x = randn(n)
)

lp_result = lp(@formula(leads(y) ~ x), df; horizon=12)
nothing # hide
```

## Robust Standard Errors

LocalProjections.jl integrates with CovarianceMatrices.jl for robust inference. Each
result stores a covariance estimator (HC1 by default, `CR1(unit)` for panels fitted with
`unit`); `lp_result + vcov(estimator)` returns a copy that uses `estimator` at every
horizon. `stderror`, `summarize`, the plots and `as_irf_result` all use the stored
estimator. Cluster estimators name their clusters by column, e.g. `vcov(CR1(:id))`, and
each horizon is clustered on the rows it uses. Driscoll-Kraay standard errors for panels
name the time and unit columns the same way:
`vcov(DriscollKraay(Bartlett(4); tis = :t, iis = :id))`.

### Heteroskedasticity-Robust (HC)

```@example infer
# HC1 (default)
se_hc1 = stderror(lp_result; term=:x)
println("HC1 standard errors: ", round.(se_hc1, digits=4))

# HC3 (more conservative)
lp_hc3 = lp_result + vcov(HC3())
se_hc3 = stderror(lp_hc3; term=:x)
println("HC3 standard errors: ", round.(se_hc3, digits=4))
```

### HAC (Newey-West style)

For time series with autocorrelated errors:

```@example infer
# Bartlett kernel with Newey-West bandwidth
lp_nw = lp_result + vcov(Bartlett{NeweyWest}())
se_nw = stderror(lp_nw; term=:x)
println("Newey-West SEs: ", round.(se_nw, digits=4))

# Parzen kernel
se_parzen = stderror(lp_result + vcov(Parzen{NeweyWest}()); term=:x)
println("Parzen SEs: ", round.(se_parzen, digits=4))
```

### Fixed Bandwidth HAC

```@example infer
# Fixed bandwidth of 5
se_fixed = stderror(lp_result + vcov(Bartlett(5)); term=:x)
println("Fixed bandwidth SEs: ", round.(se_fixed, digits=4))
```

### Equal-Weighted Cosine (EWC)

The EWC estimator of Lazarus, Lewis, Stock and Watson (2018) averages `B` cosine-weighted
periodogram terms. `ewc_bandwidth` gives their rule ``B = \lfloor 0.41\,T_0^{2/3} \rfloor``
from the horizon-0 sample, to be held fixed across horizons. Bands on an EWC covariance
use Student-``t_B`` critical values instead of normal ones (fixed-smoothing asymptotics),
so they are wider than a normal band with the same standard errors;
`LocalProjections.critical_value(EWC(B), 0.90)` is the value used.

```@example infer
B = ewc_bandwidth(lp_result)
lp_ewc = lp_result + vcov(EWC(B))
summarize(lp_ewc; term=:x, level=0.90)
```

## Summary Tables with `summarize()`

Get an `IRFSummary` table with coefficients, standard errors, and confidence intervals:

```@example infer
summary_irf = summarize(lp_nw)
println(summary_irf)
```

### Overriding the estimator

Passing an estimator is the same as `summarize(lp_result + vcov(estimator))`:

```@example infer
summary_irf = summarize(lp_result, HC1())
println(summary_irf)
```

### Scaling for Percentages

```@example infer
summary_pct = summarize(lp_result, HC1(); scale=100, level=0.90)
println(summary_pct)
```

### One-standard-deviation shocks

By default the response is to a shock that moves `x` by one unit (`UnitEffect()`).
With `normalization = UnitStd()` it is the response to a one-standard-deviation shock:
`σ̂ β_h`, where `σ̂ = shockstd(lp_result)` is the standard deviation of the residual of
`x` on the other regressors over the rows of horizon 0. The standard errors come from
the delta method, which includes the sampling error of `σ̂` and its covariance with
`β_h`, estimated with the stored covariance estimator:

```math
\operatorname{Var}(\hat\sigma \hat\beta_h) \approx
\sigma^2 \operatorname{Var}(\hat\beta_h) + \beta_h^2 \operatorname{Var}(\hat\sigma)
+ 2 \sigma \beta_h \operatorname{Cov}(\hat\beta_h, \hat\sigma).
```

Multiplying the unit-effect bands by `σ̂` instead treats `σ̂` as known and gives bands
that are too narrow, most of all at short horizons, where `β_h` is large relative to
its standard error.

```@example infer
lp_std = lp(@formula(leads(y) ~ x + lags(y, 2) + lags(x, 2)), df; horizon = 12)
shockstd(lp_std)
```

```@example infer
println(summarize(lp_std; normalization = UnitStd()))
```

`as_irf_result` and the plots take the same keyword. IV projections (`lpiv`) identify
the response to a unit change in the instrumented variable but not the size of the
structural shock, so `UnitStd()` is an error for them.

A bias-corrected projection (`biascorrect`) takes `UnitStd()` too: the response is `σ̂`
times the corrected path. `UnitStd()` is an error where the horizon-0 residual does not
measure the shock: state-dependent projections (the regime columns are zero outside
their regime) and projections with a horizon-tracking regressor. Joint inference
(below) takes the same keyword: `jointvcov(lp_std; normalization = UnitStd())` is the
covariance of `σ̂ β_h` across horizons, with the sampling error of `σ̂` that every
horizon shares, and `bands = :supt` builds the simultaneous band from its correlation.

### Different Confidence Levels

```@example infer
# 68% CI (approx. 1 SE)
summary_68 = summarize(lp_result, HC1(); level=0.68)
println("68% CI width: ", round.(summary_68.upper .- summary_68.lower, digits=3))

# 99% CI
summary_99 = summarize(lp_result, HC1(); level=0.99)
println("99% CI width: ", round.(summary_99.upper .- summary_99.lower, digits=3))
```

## Joint Inference Across Horizons

The bands above are *pointwise*: each covers its own horizon with probability
`level`, so they cannot test hypotheses that involve several horizons (is the
response zero everywhere? is it monotone?). The estimates of different horizons
come from regressions on overlapping samples and are correlated. `jointvcov`
estimates their covariance by stacking the scores of every horizon on one time axis
(Stata's `suest`), under the stored estimator, with the pointwise standard errors on
its diagonal:

```@example infer
V = jointvcov(lp_result; term=:x)
round.(V[1:4, 1:4], digits=5)
```

`jointtest` is the Wald test that the response equals `value` (0 by default) at all
`horizons` (all of them by default). Its reference distribution follows the
estimator: ``\chi^2_m`` for HC and kernel HAC, and the fixed-smoothing
``F_{m,B-m+1}`` for `EWC(B)`, which needs ``B \ge m``.

```@example infer
jointtest(lp_result; term=:x)
```

```@example infer
jointtest(lp_ewc; term=:x, horizons=0:6)
```

A *simultaneous* band covers the whole response with probability `level`.
The sup-t band of Montiel Olea and Plagborg-Møller (2019) widens the pointwise one
by a common critical value ``c``, the `level` quantile of
``\max_h |\hat\theta_h - \theta_h| / \mathrm{se}_h``, which is simulated from the
correlation in `jointvcov` (for `EWC(B)`, from its fixed-smoothing limit).
`bands = :supt` builds it in `summarize`, `plot`, `irfplot` and `as_irf_result`:

```@example infer
supt_critical_value(lp_result; term=:x, level=0.90)   # vs 1.645 pointwise
```

```@example infer
summarize(lp_result; term=:x, level=0.90, bands=:supt)
```

Any shape restriction can be read off the simultaneous band: if no function with
the hypothesized shape fits inside it, the hypothesis is rejected at `1 - level`.
The critical value is simulated with a fixed default seed (100,000 draws, Monte
Carlo error up to about 0.01 at 95%); pass `rng` and `ndraws` to `supt_critical_value` to
change them. Joint inference covers OLS and IV projections on a single time series
with HC0–HC5, kernel HAC or EWC estimators; panels, `fe()` and cluster or
Driscoll–Kraay estimators throw.

## Weak Instruments: Anderson–Rubin Sets

The band `coef ± c * se` of an IV projection (`lpiv`) relies on a strong first stage.
With a weak instrument the IV estimate is biased towards OLS and far from normal, and
the band undercovers. The Anderson–Rubin set avoids the problem by never dividing by
the first stage: a value ``b`` belongs to it when the instruments do not explain
``y_{t+h} - b\,x_t`` given the controls. Its coverage is `level` whatever the strength
of the instruments, and Stock and Watson (2018) recommend it for local projections
with an external instrument.

```@example infer
rng = Xoshiro(7)
z, u = randn(rng, n), randn(rng, n)
v = randn(rng, n) .+ 0.8 .* u
iv_df = DataFrame(z = z, x = 0.6 .* z .+ v, x_weak = 0.12 .* z .+ v)
iv_df.y = cumsum(0.5 .* iv_df.x .+ u)
iv_df.y_weak = cumsum(0.5 .* iv_df.x_weak .+ u)

iv_strong = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z) + lags(y, 1)), iv_df; horizon=8) +
    vcov(Bartlett(4))
arconfint(iv_strong; level=0.90)
```

`arconfint` returns one set per horizon, under the stored estimator (or
`arconfint(lpiv, estimator)`). With a strong instrument it is an interval close to the
usual one; `bands = :ar` puts it in `summarize`, `plot`, `irfplot` and
`as_irf_result`:

```@example infer
summarize(iv_strong; level=0.90, bands=:ar)
```

The set is bounded exactly when the instruments are significant in the first stage
at the same level. When they are not, the data cannot rule out arbitrarily large
values, and the set says so: it is the whole real line, or everything outside an
interval (`shape` is `:line` or `:rays`).

```@example infer
iv_weak = lpiv(TSLS(), @formula(leads(y_weak) ~ (x_weak ~ z) + lags(y_weak, 1)), iv_df;
    horizon=8) + vcov(Bartlett(4))
arconfint(iv_weak; level=0.90)
```

A band shows such a set as its smallest enclosing interval, with infinite bounds, and
a plot draws nothing at those horizons; `summarize` and the plots warn when that
happens. `artest` is the test behind the sets, for any hypothesized `value` (a number
or one per horizon):

```@example infer
artest(iv_strong; value=0.5)
```

There are two forms of the statistic, which agree in large samples under the null
hypothesis. `variant = :wald` (the default, `bands = :ar`) is the Wald statistic of
the instruments in the regression of ``y_{t+h} - b\,x_t`` on controls and instruments,
with Regress.jl's conventions; it is the "Anderson–Rubin Wald test" of Stata's `ivreg2`
up to the factor ``n/(n-K)``. `variant = :lm` (`bands = :arlm`) is the score form, with
the residuals of the regression on the controls alone; it is the default of Stata's
`weakiv`, and its sets are usually wider.

```@example infer
arconfint(iv_strong; level=0.90, variant=:lm)
```

With several instruments the statistic has as many degrees of freedom and also tests
the overidentifying restrictions, so the set can be empty. Anderson–Rubin sets cover
one endogenous regressor, any IV estimator (the set does not depend on it), panels,
`fe()`, state dependence (one regime's coefficient) and HC, kernel HAC, `EWC(B)`,
cluster and Driscoll–Kraay estimators.

## Plotting IRFs

Using Plots.jl with our plot recipes:

```@example infer
using Plots

# Basic plot with 95% CI
plot(lp_result, HC1())
```

### Customizing Plots

```@example infer
# Multiple confidence levels, scaled
plot(lp_result, HC1();
     levels=[0.68, 0.95],
     title="Impulse Response Function",
     xlabel="Horizon",
     ylabel="Response",
     legend=:topright)
```

### Simultaneous Bands

```@example infer
plot(lp_result, HC1(); levels=[0.90], bands=:supt, title="90% sup-t band")
```

### Anderson–Rubin Bands

```@example infer
plot(iv_strong; levels=[0.68, 0.90], bands=:ar, title="Anderson–Rubin bands")
```

### Comparing Variance Estimators

```@example infer
p1 = plot(lp_result, HC1(); title="HC1", legend=false)
p2 = plot(lp_result, HC3(); title="HC3", legend=false)
p3 = plot(lp_result, Bartlett{NeweyWest}(); title="Newey-West", legend=false)

plot(p1, p2, p3, layout=(1,3), size=(900, 300))
```

## Available Variance Estimators

| Estimator | Description |
|-----------|-------------|
| `HC0()` - `HC5()` | Heteroskedasticity-consistent (White) |
| `Bartlett{NeweyWest}()` | HAC with Newey-West bandwidth |
| `Bartlett(bw)` | HAC with fixed bandwidth |
| `Parzen{NeweyWest}()` | HAC with Parzen kernel |
| `QuadraticSpectral{Andrews}()` | HAC with QS kernel |
| `EWC(B)` | Equal-weighted cosine, Student-``t_B`` bands (`B = ewc_bandwidth(lp_result)`) |

See [CovarianceMatrices.jl documentation](https://gragusa.github.io/CovarianceMatrices.jl/stable/) for more options.
