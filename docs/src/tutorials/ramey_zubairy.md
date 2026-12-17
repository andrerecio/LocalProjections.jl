# Tutorial 4: Ramey–Zubairy Cumulative Fiscal Multipliers

This tutorial replicates the **baseline (linear) cumulative government-spending
multipliers** of Ramey and Zubairy (2018, *JPE*), "Government Spending
Multipliers in Good Times and in Bad: Evidence from US Historical Data".

The reference implementation is the Stata program `jordagk.do` in the authors'
replication package. Its "ESTIMATION OF CUMULATIVE" block is what we reproduce
here.

## The estimand

Ramey and Zubairy use the Gordon–Krenn normalisation: every variable is divided
by an estimate of *potential* GDP, so that regression coefficients are already
in dollar-for-dollar units and no ex-post conversion factor is needed. With

```math
y_t = \frac{\text{real GDP}_t}{\text{potential GDP}_t},
\qquad
g_t = \frac{\text{nominal gov.\ purchases}_t / P_t}{\text{potential GDP}_t},
```

the *one-step* cumulative multiplier at horizon ``h`` is the coefficient
``m_h`` in the 2SLS regression

```math
\sum_{j=0}^{h} y_{t+j}
  \;=\; m_h \sum_{j=0}^{h} g_{t+j}
  \;+\; \gamma' w_{t-1} \;+\; u_{t+h},
\qquad
\sum_{j=0}^{h} g_{t+j} \ \text{ instrumented by the shock } s_t ,
```

where ``w_{t-1}`` collects four lags of the controls and a constant. Two shocks
are used:

| Shock | Instrument ``s_t`` | Controls ``w_{t-1}`` |
|---|---|---|
| Military news | `newsy` ``= \text{news}_t / (\text{potential GDP}_{t-1} P_{t-1})`` | 4 lags of `newsy`, `y`, `g` |
| Blanchard–Perotti | `g` (current spending, taken as predetermined) | 4 lags of `y`, `g` |

This is *not* the "two-step" multiplier — the ratio of the cumulative sums of
separately estimated impulse responses — which Ramey and Zubairy also report and
which is computed further below.

## The dataset

`docs/src/data/ramey_zubairy.csv` is the cleaned analysis file, built from
`rzdatnew.csv` in the replication package with exactly the variable definitions
of `jordagk.do`. It is quarterly, 1889Q1–2015Q4 (508 observations).

| Column | Definition (`jordagk.do`) |
|---|---|
| `quarter` | date as a decimal year (`1889.0`, `1889.25`, …) |
| `y` | `rgdp / rgdp_pott6` |
| `g` | `(ngov / pgdp) / rgdp_pott6` |
| `newsy` | `news / (L.rgdp_pott6 * L.pgdp)` |
| `taxy` | `nfedcurrreceipts_nipa / ngdp` |
| `debty` | `pubfeddebt_treas / L.ngdp` |
| `infl` | `400 * D.log(pgdp)` |
| `unemp` | civilian unemployment rate |
| `slack` | `unemp >= 6.5` |
| `zlb` | `zlb_dummy` |
| `recession` | NBER recession indicator |
| `wwii` | `quarter >= 1941.5 & quarter < 1946` (rationing period) |
| `ag` | Auerbach–Gorodnichenko state, `exp(-1.5 z)/(1 + exp(-1.5 z))` |
| `y_cbo`, `g_cbo`, `newsy_cbo` | as above but normalised by `rgdp_potcbo` |

Two conventions are worth flagging:

* Pre-1889 rows are dropped **before** any lag or lead is formed, exactly as in
  `jordagk.do`, so `L.` at 1889Q1 is missing and `newsy` starts in 1890Q1.
* Stata evaluates `gen slack = unemp >= 6.5` to `1` when `unemp` is missing.
  We emit `missing` instead. The two differ only over 1889Q1–1889Q4. No linear
  or news-shock regression reaches those rows, but the state-dependent
  Blanchard–Perotti regressions start in 1890Q1 and read the state of 1889Q4:
  Stata places that quarter in the slack regime, here it drops out. See the
  state-dependence section below.

## Estimation

The endogenous regressor ``\sum_{j=0}^{h} g_{t+j}`` moves with the horizon, and
so does the response. Both are expressed with `cumul`, which tracks the
projection horizon on either side of the formula (see the "Horizon-tracking
right-hand-side terms" note in the [`lpiv`](@ref) docstring), so the whole
multiplier path is one call:

```julia
using LocalProjections, DataFrames, CSV
using StatsModels: @formula
using CovarianceMatrices: Bartlett, NeweyWest

rz = CSV.read(joinpath(@__DIR__, "..", "data", "ramey_zubairy.csv"),
              DataFrame; missingstring = "")
rz.bp = rz.g          # Blanchard-Perotti shock: current spending

news = lpiv(TSLS(), @formula(cumul(y) ~ (cumul(g) ~ newsy) +
                             lags(newsy, 4) + lags(y, 4) + lags(g, 4)), rz; horizon = 20)

bp   = lpiv(TSLS(), @formula(cumul(y) ~ (cumul(g) ~ bp) +
                             lags(y, 4) + lags(g, 4)), rz; horizon = 20)

summarize(news, Bartlett{NeweyWest}())   # multiplier path, s.e. and bands
summarize(bp,   Bartlett{NeweyWest}())
```

The multiplier is the coefficient on `cumul(g)`, which is what `shock` picks by
default, so `summarize` needs no `term`. The design `lpiv` builds is exactly
the one `ivreg2` builds for
`ivreg2 f{h}cumuly (f{h}cumulg = bp) L(1/4).y L(1/4).g` — a constant, four lags
of each control, and the cumulative-spending regressor last:

```julia
julia> bp.coef_names
10-element Vector{String}:
 "(Intercept)"
 "y_lag1"
 "y_lag2"
 "y_lag3"
 "y_lag4"
 "g_lag1"
 "g_lag2"
 "g_lag3"
 "g_lag4"
 "cumul(g)"

julia> nobs(bp)[[1, 9, 21]]   # h = 0, 8, 20
3-element Vector{Int64}:
 504
 496
 484
```

Those sample sizes are Stata's exactly: 1890Q1 through 2015Q4 minus the horizon.

## Results

Full sample, 1889Q1–2015Q4, four lags, no trends, no tax controls, WWII
rationing *not* omitted — the shipped defaults of `jordagk.do`. `RZ` is the
authors' published `multlin1`/`seylin` from
`Multiplier-Standard-Errors.xlsx`. Standard errors use the automatic
Newey–West bandwidth.

![Ramey–Zubairy replication](../assets/ramey_zubairy_replication.png)

The figure shows the impulse responses behind the two-step multiplier, the
one-step multiplier and the Montiel Olea–Pflueger effective *F* of its first
stage (`weakivtest`), with 90% Newey–West bands. It is regenerated by
`julia +1.13 --project=docs docs/make_rz_figure.jl`.

| h | news | s.e. | RZ | RZ s.e. | BP | s.e. | RZ | RZ s.e. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.306 | 0.326 | 1.255 | 0.329 | 0.179 | 0.150 | 0.208 | 0.155 |
| 1 | 1.060 | 0.265 | 1.035 | 0.235 | 0.223 | 0.121 | 0.235 | 0.143 |
| 2 | 0.847 | 0.176 | 0.820 | 0.155 | 0.257 | 0.106 | 0.257 | 0.133 |
| 3 | 0.706 | 0.128 | 0.695 | 0.123 | 0.254 | 0.103 | 0.251 | 0.133 |
| 4 | 0.680 | 0.101 | 0.674 | 0.097 | 0.272 | 0.106 | 0.271 | 0.132 |
| 6 | 0.677 | 0.078 | 0.673 | 0.074 | 0.356 | 0.099 | 0.353 | 0.119 |
| **8** | **0.669** | 0.062 | 0.667 | 0.060 | **0.413** | 0.090 | 0.411 | 0.104 |
| 10 | 0.706 | 0.055 | 0.705 | 0.053 | 0.442 | 0.090 | 0.439 | 0.102 |
| 12 | 0.719 | 0.052 | 0.717 | 0.052 | 0.461 | 0.092 | 0.458 | 0.102 |
| 14 | 0.717 | 0.046 | 0.716 | 0.046 | 0.473 | 0.095 | 0.471 | 0.105 |
| **16** | **0.710** | 0.044 | 0.708 | 0.046 | **0.469** | 0.108 | 0.467 | 0.119 |
| 18 | 0.715 | 0.047 | 0.713 | 0.053 | 0.456 | 0.121 | 0.453 | 0.133 |
| 20 | 0.729 | 0.055 | 0.727 | 0.063 | 0.443 | 0.127 | 0.440 | 0.139 |

Horizons 8 and 16 are the two-year and four-year multipliers reported in the
paper. The headline finding reproduces: the multiplier is well below one over
the full sample — about 0.67 at two years for the news shock and about 0.41 for
the Blanchard–Perotti shock.

Every point estimate lands within **0.19 published standard errors** of the
authors' value, with a median deviation of 0.03 standard errors across the two
shocks and 21 horizons. The residual gap is most likely a data-vintage
difference: `Multiplier-Standard-Errors.xlsx` is dated 21 November 2016 while
the shipped `RZDAT.xlsx` was revised on 28 November 2016.

## Standard errors

The published standard errors come from `ivreg2 …, robust bw(auto)`. Both that
and `CovarianceMatrices.Bartlett{NeweyWest}` implement the Newey–West (1994)
automatic bandwidth, and they agree on the kernel and on what the bandwidth
parameter means. They differ in two ways. Regress.jl multiplies every long-run
variance by the finite-sample factor ``n/(n-k)``, on IV as on OLS models, while
`ivreg2` applies none; with ``n \approx 500`` and ``k = 10`` or ``14`` that
raises the standard errors by 1–1.5%. And the two implementations select
different bandwidths on the same regression, which matters more: the
standard errors in the table are 0.77–1.14 times the published ones. With a
fixed bandwidth, `Bartlett(bw)` equals `ivreg2 …, robust bw(bw)` once the
``n/(n-k)`` factor is removed. Section 8 of
[the inference procedures guide](../inference_procedures_guide.md) gives the
formula each side implements and measures the difference horizon by horizon.

## The two-step multiplier

The alternative Ramey–Zubairy estimator takes the ratio of the cumulative sums
of the separately estimated impulse responses of `y` and `g`.

```julia
function twostep_multiplier(rz, shock::Symbol; hmax = 20)
    fy, fg = shock === :newsy ?
        (@formula(leads(y) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
         @formula(leads(g) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4))) :
        (@formula(leads(y) ~ bp + lags(y, 4) + lags(g, 4)),
         @formula(leads(g) ~ bp + lags(y, 4) + lags(g, 4)))
    ry, rg = lp(fy, rz; horizon = hmax), lp(fg, rz; horizon = hmax)
    by = coefpath(ry; term = shock)
    bg = coefpath(rg; term = shock)
    DataFrame(h = 0:hmax, irf_y = by, irf_g = bg,
              multiplier = cumsum(by) ./ cumsum(bg))
end
```

The two estimators agree closely here — the largest gap across the 21 horizons
is 0.0031 for the news shock and 0.0004 for the Blanchard–Perotti shock —
because the one-step regressions run on the same sample as the
impulse-response regressions. Ramey and Zubairy note that in other
specifications the two diverge, and the reason is precisely that the samples
differ.

## HAR inference for the impulse responses

The Newey–West bands above pair a kernel variance estimator with normal
critical values. Lazarus, Lewis, Stock & Watson (2018) recommend instead the
equal-weighted-cosine (EWC) estimator with
``B = \lfloor 0.41\, T_0^{2/3} \rfloor`` cosine terms, paired with
Student-``t_B`` critical values from fixed-smoothing asymptotics. [`ewc_bandwidth`](@ref) computes ``B`` from the
horizon-zero sample, and `summarize`, `plot` and `as_irf_result` switch to the
``t_B`` critical values whenever the estimator is `EWC(B)`.

The figure shows the news-shock impulse responses behind the two-step
multiplier with 68% and 90% EWC bands. The point estimates are unchanged; the
dashed lines are the 90% automatic Newey–West band with normal critical values,
for comparison.

![EWC bands for the news-shock impulse responses](../assets/ramey_zubairy_ewc.png)

```julia
using Plots
using CovarianceMatrices: EWC

irf_y = lp(@formula(leads(y) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
           rz; horizon = 20)
irf_g = lp(@formula(leads(g) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
           rz; horizon = 20)

B = ewc_bandwidth(irf_g)            # 25, from the T₀ = 500 rows of the h = 0 sample

summarize(irf_y, EWC(B); term = :newsy, level = 0.90)     # Student-t₂₅ bands
plot(irf_g, EWC(B); term = :newsy, levels = [0.68, 0.90])
```

With ``B = 25`` the 90% critical value is 1.708 instead of the normal 1.645. At
the peaks the EWC standard errors are 2–5% above the Newey–West ones, so the
band around the GDP peak of 0.29 at ten quarters widens from [0.16, 0.42] to
[0.16, 0.43], and the one around the spending peak of 0.37 at eleven quarters
from [0.15, 0.58] to [0.13, 0.60]. At short horizons the ranking reverses:
between two and five quarters the EWC standard errors are 13–45% smaller.

The conclusions barely move. The spending band excludes zero through horizon
18 under both procedures, and the GDP band through horizon 14; after that it
includes zero at horizons 15–16, where Newey–West only does so at 15. The
figure is regenerated by `julia +1.13 --project=docs docs/make_rz_ewc_figure.jl`.

EWC inference is confined to the impulse responses here. `weakivtest` rejects
`EWC`, because the Montiel Olea–Pflueger critical values assume a consistently
estimated weight matrix, so the weak-instrument diagnostic of the multiplier
regressions stays on the kernel HAC covariance.

## Bias correction and bootstrap bands for the impulse responses

The impulse responses behind the two-step multiplier are OLS local projections,
so they can be run through the procedure the Montiel Olea, Plagborg-Møller,
Qian & Wolf (2025) replication suite recommends: the Herbst–Johannsen
[`biascorrect`](@ref) applied to the path, and [`varbootstrap`](@ref), the VAR
residual moving-block bootstrap with a Pope-corrected data-generating process
and Hall percentile-``t`` bands. Both corrections are on by default. The
multiplier regressions themselves are out of scope: `varbootstrap` rejects
`lpiv` results and horizon-tracking regressors.

The VAR columns must be free of `missing` values. `newsy` starts in 1890Q1, so
the four leading rows are dropped; the local-projection samples are unchanged
because those rows never enter any regression.

### Four lags: the Ramey–Zubairy specification

![Bias-corrected bootstrap, 4 lags](../assets/ramey_zubairy_bootstrap_lags4.png)

```julia
using Random, Plots

rzc = dropmissing(rz, [:newsy, :y, :g])

irf_y = lp(@formula(leads(y) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
           rzc; horizon = 20)
irf_g = lp(@formula(leads(g) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
           rzc; horizon = 20)

# Same seed for both responses: identical artificial samples.
boot_y = varbootstrap(irf_y, rzc; vars = [:newsy, :y, :g], nlags = 4,
                      nboot = 1000, rng = Xoshiro(20260916))
boot_g = varbootstrap(irf_g, rzc; vars = [:newsy, :y, :g], nlags = 4,
                      nboot = 1000, rng = Xoshiro(20260916))

summarize(boot_y; level = 0.90)     # bias-corrected path, Hall percentile-t bands
plot(boot_g; levels = [0.68, 0.90])
```

`vars` is the VAR data vector in identification order, shock first. It must
contain every variable the formula refers to, since the complete local
projection is re-estimated in each draw.

Both responses are hump-shaped: GDP peaks at about 0.30 ten quarters after the
shock, spending at about 0.38 after eleven. The bias correction raises the
paths by at most 0.02 on this long sample, which is the gap between the solid
and dashed lines in the figure. The 90% band for GDP excludes zero through
horizon 13, the one for spending from horizon 1 to 17. All 1000 draws estimate
successfully (`boot_y.nfail == 0`) and the Pope correction applies in full
(`boot_y.pope_delta == 1.0`).

### Lag order selected by AIC

The reference selects the VAR order by AIC over ``p = 1, \dots, 10`` and uses
it both for the local-projection controls and for the bootstrap VAR.
[`lagselect`](@ref) ports that rule:

![Bias-corrected bootstrap, 9 lags](../assets/ramey_zubairy_bootstrap_lags9.png)

```julia
sel = lagselect(rzc, [:newsy, :y, :g]; maxlags = 10, criterion = :aic)
nlags(sel)                          # 9  (BIC would pick 2)
DataFrame(sel)                      # the AIC and BIC paths over p = 1:10

irf_y = lp(@formula(leads(y) ~ newsy + lags(newsy, 9) + lags(y, 9) + lags(g, 9)),
           rzc; horizon = 20)
irf_g = lp(@formula(leads(g) ~ newsy + lags(newsy, 9) + lags(y, 9) + lags(g, 9)),
           rzc; horizon = 20)

boot_y = varbootstrap(irf_y, rzc; vars = [:newsy, :y, :g], nlags = 9,
                      nboot = 1000, rng = Xoshiro(20260916))
boot_g = varbootstrap(irf_g, rzc; vars = [:newsy, :y, :g], nlags = 9,
                      nboot = 1000, rng = Xoshiro(20260916))

summarize(boot_y; level = 0.90)
plot(boot_g; levels = [0.68, 0.90])
```

`@formula` takes a literal lag count, so the selected order is read off
`nlags(sel)` and written into the formula by hand; the same value goes to
`nlags` in `varbootstrap` so the controls and the bootstrap VAR agree.

The extra lags leave the shape intact. Both responses now peak eleven quarters
out, at about 0.29 for GDP and 0.39 for spending. The bands widen at long
horizons and become right-skewed: at the GDP peak the upper half-width is
nearly twice the lower one. The GDP band excludes zero through horizon 19 and
the spending band from horizon 1 to 16. Again no draw fails and the Pope
correction applies in full.

Bands are pointwise across horizons, not simultaneous. Each bootstrap of 1000
draws takes a few seconds. The figures are regenerated by
`julia +1.13 --project=docs docs/make_rz_bootstrap_figure.jl`.

## State-dependent multipliers

The question in the paper's title is whether the multiplier is larger when
there is slack. Ramey and Zubairy let every coefficient depend on the state of
the economy in the *previous* quarter, ``I_{t-1} = 1`` when unemployment was at
or above 6.5%:

```math
\sum_{j=0}^{h} y_{t+j}
  = (1 - I_{t-1}) \Big[ \alpha_{A,h} + m_{A,h} \sum_{j=0}^{h} g_{t+j} + \gamma_{A,h}' w_{t-1} \Big]
  + I_{t-1} \Big[ \alpha_{B,h} + m_{B,h} \sum_{j=0}^{h} g_{t+j} + \gamma_{B,h}' w_{t-1} \Big]
  + u_{t+h},
```

with ``(1 - I_{t-1}) s_t`` and ``I_{t-1} s_t`` as instruments. `jordagk.do`
builds the interacted variables by hand (`rec0newsy`, `expf8cumulg`,
`recy1`, …). Here it is the `state` keyword of [`lp`](@ref) and [`lpiv`](@ref),
which splits the intercept, the controls, the endogenous regressor and the
instrument by regime; `statelag = 1` is the default, and `regimes` names the
coefficients of the regimes ``1 - I`` and ``I``:

```julia
using CovarianceMatrices: Bartlett, NeweyWest

news_s = lpiv(TSLS(), @formula(cumul(y) ~ (cumul(g) ~ newsy) +
                               lags(newsy, 4) + lags(y, 4) + lags(g, 4)), rz;
              horizon = 20, state = :slack, regimes = ("exp", "rec"))

hac = Bartlett{NeweyWest}()
summarize(news_s, hac; term = Symbol("cumul(g)_exp"))   # low unemployment
summarize(news_s, hac; term = Symbol("cumul(g)_rec"))   # slack
statetest(news_s, hac)                       # H0: the two multipliers are equal
weakivtest(news_s + vcov(hac); regime = "rec")   # Montiel Olea–Pflueger, slack regime
```

The impulse responses by state are the same keyword on `lp`:

```julia
irf_s = lp(@formula(leads(y) ~ newsy + lags(newsy, 4) + lags(y, 4) + lags(g, 4)), rz;
           horizon = 20, state = :slack, regimes = ("exp", "rec"))
plot(irf_s, hac; term = :newsy_rec, levels = [0.68, 0.90])
```

Multipliers, automatic Newey–West standard errors in parentheses, and the
p-value of [`statetest`](@ref):

| h | news: low unemp. | news: slack | p | BP: low unemp. | BP: slack | p |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.644 (0.121) | 0.461 (0.169) | 0.376 | 0.211 (0.112) | 0.617 (0.158) | 0.037 |
| **8** | **0.591** (0.094) | **0.620** (0.092) | 0.827 | **0.325** (0.096) | **0.700** (0.112) | 0.008 |
| 12 | 0.683 (0.107) | 0.653 (0.067) | 0.813 | 0.346 (0.091) | 0.724 (0.098) | 0.004 |
| **16** | **0.660** (0.143) | **0.680** (0.056) | 0.901 | **0.337** (0.110) | **0.782** (0.101) | 0.002 |
| 20 | 0.657 (0.182) | 0.714 (0.058) | 0.775 | 0.297 (0.126) | 0.805 (0.111) | 0.001 |

These are the paper's results: with the military-news shock the two-year
multiplier is about 0.6 in both states and the difference is nowhere near
significant; with the Blanchard–Perotti shock the slack multiplier is larger,
about 0.7 against 0.3, but still below one.

![Ramey–Zubairy multipliers by state](../assets/ramey_zubairy_state.png)

The figure shows both multipliers by state with 68% and 90% Newey–West bands,
the linear multiplier dashed; horizons 0 and 1, where the news instrument is
very weak, are left out. It is regenerated by
`julia +1.13 --project=docs docs/make_rz_state_figure.jl`.

The instrument is where the states differ. The effective *F* of the news shock
is at most 10.0 in the low-unemployment state (2.4 on impact, 7–10 from
`h = 4` on), below the 23.1 threshold for a 10% worst-case bias, while under
slack it is between 38 and 1700 from `h = 2` on — the military news that
identifies the multiplier arrives mostly in slack periods. In both states the
instrument is weak on impact (effective *F* of about 2 at `h = 0, 1`).
Ramey and Zubairy report exactly this and respond with Anderson–Rubin
inference (`jordagk_ar.do`); see "Anderson–Rubin confidence sets" below.

Both regimes are estimated in one regression. Ramey and Zubairy instead run one
regression per regime, leaving the other regime's spending out
(`ivreg2 f8cumuly (recf8cumulg = rec0newsy) …`), and the joint regression only
for the test. Because the regime blocks never overlap, the three give the same
multipliers and the same standard errors, and `weakivtest(...; regime)` is the
weak-instrument test of the one-regime regression. All of it has been
checked against `ivreg2` with a fixed bandwidth, once the ``n/(n-k)`` factor
is removed from the standard errors and the test: coefficients, standard
errors, first-stage *F*s and the equality test agree to about ``10^{-10}``.

One quarter separates this table from the authors' Blanchard–Perotti column:
1890Q1, which Stata classifies as slack because `unemp` is missing in 1889Q4
(see "The dataset"). Recoding `rz.slack = coalesce.(rz.slack, 1)` reproduces
their sample; the slack multiplier moves by at most 0.004.

### Anderson–Rubin confidence sets

Where the instrument is weak, the band `multiplier ± c * se` cannot be trusted.
[`arconfint`](@ref) inverts the Anderson–Rubin test instead: a multiplier `m`
is in the set when the news shock does not explain ``\sum_j y_{t+j} - m \sum_j
g_{t+j}`` given the controls, a statement whose size does not depend on the
first stage.

```julia
arconfint(news, hac; level = 0.90)                                    # linear
arconfint(news_s, hac; term = Symbol("cumul(g)_exp"), level = 0.90)   # low unemployment
arconfint(news_s, hac; term = Symbol("cumul(g)_rec"), level = 0.90)   # slack
artest(news, hac; value = 1)                                          # H0: multiplier = 1

summarize(news, hac; level = 0.90, bands = :ar)      # the same sets as a band
plot(news, hac; levels = [0.90], bands = :ar)
```

90% sets for the news shock, automatic Newey–West bandwidth; the first column
is the usual band of the linear model:

| h | linear, usual | linear, AR | low unemp., AR | slack, AR |
|---:|:---:|:---:|:---:|:---:|
| 0 | [0.771, 1.842] | [0.851, 2.197] | [0.640, 46.77] | (−∞, 1.193] ∪ [5.413, ∞) |
| 1 | [0.624, 1.495] | [0.659, 1.967] | [0.663, 13.01] | (−∞, −0.372] ∪ [161.8, ∞) |
| 2 | [0.557, 1.137] | [0.572, 1.322] | [0.630, 463.2] | [−0.738, 0.414] |
| 4 | [0.513, 0.847] | [0.536, 0.925] | [0.435, 1.002] | [0.196, 0.785] |
| 8 | [0.568, 0.770] | [0.583, 0.810] | [0.422, 0.801] | [0.468, 0.773] |
| 12 | [0.633, 0.805] | [0.648, 0.847] | [0.508, 0.933] | [0.533, 0.756] |
| 16 | [0.638, 0.782] | [0.639, 0.806] | [0.370, 0.917] | [0.576, 0.765] |
| 20 | [0.640, 0.819] | [0.636, 0.845] | [0.318, 1.021] | [0.601, 0.799] |

The sets tell the same story as the effective *F*. On impact they are very
wide or unbounded: under slack at `h = 0, 1` the set is everything outside an
interval, because the first stage is not significant at 10% and no large
multiplier can be ruled out. In the low-unemployment state it is bounded but
reaches 463 at `h = 2`. From the first year on the sets are intervals close to
the usual bands, shifted up a little, and the paper's conclusion survives:
the linear multiplier is below one from `h = 4` (the Anderson–Rubin p-value of
a unit multiplier is 0.055 at `h = 4` and 0.009 at `h = 8`), and so is the slack
multiplier from `h = 2`; in the low-unemployment state a unit multiplier is
rejected at 10% from `h = 8` to `h = 16` only.

`arconfint` has two forms of the statistic. The default, `variant = :wald`,
is the Wald statistic of the instrument in the regression of the null-imposed
response on controls and instrument, the "Anderson–Rubin Wald test" that
`ivreg2` prints. `variant = :lm` (`bands = :arlm`) is the score form, the
default of the `weakiv` command that `jordagk_ar.do` calls, whose variance
comes from the moments ``\tilde z_t(\tilde y_t - m\,\tilde x_t)`` under the
null, not demeaned. The two agree in large samples, but not here: the news
variable is zero in most quarters and enormous in a few, so a handful of
observations carry those moments and the score statistic cannot become large
for *any* `m`. For the linear model its 90% set at `h = 8` is [0.524, 0.892]
against [0.583, 0.810]; for the slack regime it is the whole real line at
every horizon, the statistic never reaching the 10% critical value.

Both forms have been checked against Stata with a fixed bandwidth of 6
(`ivreg2` and `weakiv` with and without `md`, the linear model, both regimes,
and the two instruments together): the score statistics agree to about
``10^{-11}`` and the Wald ones do once multiplied by ``n/(n-K)``, the factor
Regress.jl applies and Stata does not. With the authors' `bw(auto)` the
bandwidths of `ivreg2` and Regress.jl differ, as for the standard errors.

## Caveats

* `varbootstrap` and `biascorrect` do not apply to the multiplier regressions:
  both support OLS local projections only and reject `lpiv` results and
  horizon-tracking regressors. The impulse responses are covered in the
  section above.
* The Kleibergen–Paap rk Wald *F* reported by `ivreg2` is not implemented here.
  `weakivtest` returns the Montiel Olea–Pflueger effective *F* and a robust
  first-stage *F*; for the just-identified case the latter is the closer
  analogue. For the Blanchard–Perotti shock at `h = 0` the instrument *equals*
  the endogenous regressor: Regress.jl then treats the regressor as exogenous,
  so 2SLS is OLS and there is no first stage: `weakivtest(m, 0)` throws and
  `weakivtest(m)` returns `nothing` at that horizon.
* The Anderson–Rubin sets are for one multiplier at a time. The authors'
  weak-instrument-robust test of the *difference* between the states
  (`weakiv ..., strong()` in `jordagk_ar.do`, a subset test with two
  endogenous regressors) is not implemented; [`statetest`](@ref) is the Wald
  test of the difference.
* The state-dependent results are shown for the slack state. The ZLB state is
  the same call with `state = :zlb`; it has not been compared with the
  published output.
* `biascorrect` and `varbootstrap` reject state-dependent projections: both
  rest on a linear VAR.
