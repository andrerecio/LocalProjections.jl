# Anderson–Rubin tests and confidence sets for IV local projections
# (`artest`, `arconfint`, `bands = :ar` / `:arlm`).

@testmodule ARData begin
    using LocalProjections
    using LinearAlgebra: dot
    using StableRNGs: StableRNG
    using Regress: Regress
    using StatsBase: coef, vcov

    # An IV design with serially correlated, heteroskedastic errors; `pi1` and `pi2`
    # set the strength of the two instruments.
    function simulate(seed, n; pi1 = 0.5, pi2 = 0.0)
        rng = StableRNG(seed)
        z1, z2, w = randn(rng, n), randn(rng, n), randn(rng, n)
        e = zeros(n)
        for t in 2:n
            e[t] = 0.5 * e[t - 1] + randn(rng)
        end
        v = randn(rng, n) .+ 0.8 .* e
        x = pi1 .* z1 .+ pi2 .* z2 .+ 0.3 .* w .+ v
        y = 1.0 .+ 2.0 .* x .+ 0.5 .* w .+ e .* (1 .+ 0.5 .* abs.(z1))
        return (; y, x, z1, z2, w)
    end

    # The Wald statistic of the instruments in a Regress fit of `y − b x` on the
    # exogenous regressors and the instruments of horizon `h`, with the estimator of
    # the horizon (its bandwidth, if selected from the data, held at the IV model's).
    function direct(r, h, b)
        m = horizonmodel(r, h)
        pe = m.postestimation
        est = LocalProjections._ar_estimator(m.vcov_estimator, vcov(m))
        x = pe.X[:, only(pe.endo_cols)]
        fit = Regress.ols(pe.Z, pe.y .- b .* x; has_intercept = m.has_intercept) + vcov(est)
        iz = size(pe.X, 2):size(pe.Z, 2)
        d = coef(fit)[iz]
        return dot(d, Matrix(vcov(fit)[iz, iz]) \ d)
    end

    # Number of grid points where membership of the set disagrees with the statistic
    function gridmismatch(form, c, pieces; lo = -100.0, hi = 100.0, n = 8001)
        bad = 0
        for b in range(lo, hi; length = n)
            s = LocalProjections._ar_stat(form, b)
            inset = any(p -> p[1] <= b <= p[2], pieces)
            inset != (s <= c) && abs(s / c - 1) > 1.0e-6 && (bad += 1)
        end
        return bad
    end

    function readtable(path)
        lines = readlines(path)
        hdr = Symbol.(split(lines[1], ","))
        cols = [Union{Missing, Float64}[] for _ in hdr]
        for l in lines[2:end], (j, v) in enumerate(split(l, ","; keepempty = true))
            push!(cols[j], isempty(v) ? missing : parse(Float64, v))
        end
        return NamedTuple{Tuple(hdr)}(Tuple(cols))
    end

    # Ramey–Zubairy data with the Blanchard–Perotti shock; jordagk.do's
    # `gen slack = unemp >= 6.5` is 1 where `unemp` is missing
    function ramey_zubairy()
        rz = readtable(joinpath(@__DIR__, "..", "docs", "src", "data", "ramey_zubairy.csv"))
        return merge(rz, (; bp = rz.g, slack = coalesce.(rz.slack, 1.0)))
    end
end

@testitem "Anderson–Rubin: Stata weakiv and ivreg2" tags = [:ar, :verification] setup = [
    ARData,
] begin
    using LocalProjections, Test
    using CovarianceMatrices: Bartlett

    # Reference: fork stata_test/ar_compare.do (StataNow 19.5, ivreg2 4.1.12, weakiv
    # 2.4.07) on the one-step cumulative multipliers of jordagk_ar.do, -robust bw(6)-:
    #   lm     weakiv's default statistic e(ar_chi2), the score form
    #   md     weakiv, md: the Wald / minimum-distance form; at b0 = 0 it is e(archi2),
    #          the "Anderson-Rubin Wald test" of ivreg2
    # Stata applies no n/(n-K) to the long-run variance; Regress does, so the Wald
    # statistics are ours times n/(n-K), K the columns of (exogenous, instruments).
    rz = ARData.ramey_zubairy()
    f = @formula(cumul(y) ~ (cumul(g) ~ newsy) + lags(newsy, 4) + lags(y, 4) + lags(g, 4))
    hs = [0, 8, 16]
    n = [500, 492, 484]
    hac = Bartlett(6)

    lin = lpiv(TSLS(), f, rz; horizon = 16) + vcov(hac)
    @test nobs(lin)[hs .+ 1] == n
    wald(r, K; kwargs...) = artest(r; kwargs...).stat[hs .+ 1] .* n ./ (n .- K)
    lm(r; kwargs...) = artest(r; variant = :lm, kwargs...).stat[hs .+ 1]
    @test lm(lin) ≈ [5.11784441009024, 5.0088970251241, 4.45521770276479] rtol = 1.0e-9
    @test lm(lin; value = 1) ≈ [0.494600749334969, 3.93778962895816, 4.098777679844] rtol = 1.0e-9
    @test wald(lin, 14) ≈ [11.7932445149909, 18.1361385056623, 11.4554412088151] rtol = 1.0e-9
    @test wald(lin, 14; value = 1) ≈
        [0.639114057289214, 7.05438588788143, 8.77535949483293] rtol = 1.0e-9

    # Ramey and Zubairy's one-regime regressions
    st = lpiv(TSLS(), f, rz; horizon = 16, state = :slack, regimes = ("exp", "rec")) + vcov(hac)
    rec, expn = Symbol("cumul(g)_rec"), Symbol("cumul(g)_exp")
    @test lm(st; term = rec) ≈ [0.30659745287171, 2.45043077216086, 2.46414507794124] rtol = 1.0e-8
    @test lm(st; term = rec, value = 1) ≈
        [1.66774071850813, 1.29252532838539, 1.81039092307421] rtol = 1.0e-8
    @test wald(st, 27; term = rec) ≈
        [0.317545369505364, 24.7424192245459, 13.6999835805964] rtol = 1.0e-8
    @test lm(st; term = expn) ≈ [3.69531733995897, 4.62967714999619, 4.75456556122705] rtol = 1.0e-8
    @test wald(st, 27; term = expn, value = 1) ≈
        [0.2822085326649, 4.4617854863182, 4.01454745524548] rtol = 1.0e-8

    # Two instruments (jordagk_twoinstruments.do): news and Blanchard–Perotti shocks
    two = lpiv(
        TSLS(),
        @formula(cumul(y) ~ (cumul(g) ~ newsy + bp) + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
        rz; horizon = 16
    ) + vcov(hac)
    t_lm, t_w = artest(two; variant = :lm), artest(two; value = 1)
    @test t_lm.df[2:end] == fill(2, 16)
    @test t_lm.stat[[9, 17]] ≈ [5.59881250800404, 5.43560932346376] rtol = 1.0e-9
    @test t_w.stat[[9, 17]] .* n[2:3] ./ (n[2:3] .- 15) ≈
        [40.8705704316358, 25.7215541494596] rtol = 1.0e-9

    # weakiv's 95% sets at h = 8 on a grid of 800 points over [0.3, 1.1]:
    # [.465207, .977847] by default, and with -level(90)- [.537297, .837672]
    s95 = arconfint(lin; variant = :lm)
    @test only(s95.sets[9])[1] ≈ 0.465207 atol = 1.0e-3
    @test only(s95.sets[9])[2] ≈ 0.977847 atol = 1.0e-3
    s90 = arconfint(lin; variant = :lm, level = 0.9)
    @test only(s90.sets[9])[1] ≈ 0.537297 atol = 1.0e-3
    @test only(s90.sets[9])[2] ≈ 0.837672 atol = 1.0e-3
end

@testitem "Anderson–Rubin sets invert the test" tags = [:ar] setup = [ARData] begin
    using LocalProjections, Test
    using CovarianceMatrices: Bartlett, EWC, HC1, HC3, NeweyWest
    using Distributions: Chisq, quantile

    d = ARData.simulate(42, 400; pi1 = 0.5, pi2 = 0.4)
    just = @formula(leads(y) ~ (x ~ z1) + w + lags(y, 2))
    over = @formula(leads(y) ~ (x ~ z1 + z2) + w + lags(y, 2))
    for f in (just, over), est in (HC1(), HC3(), Bartlett(4), Bartlett{NeweyWest}(), EWC(10))
        r = lpiv(TSLS(), f, d; horizon = 3) + vcov(est)
        q = f === just ? 1 : 2
        for variant in (:wald, :lm)
            cs = arconfint(r; level = 0.9, variant)
            @test cs.df == fill(q, 4)
            @test cs.variant === variant
            forms, e = LocalProjections._ar_forms(r, :x, variant)
            for h in 0:3
                c = LocalProjections._ar_critical_value(e, 0.9, q)
                # every finite endpoint solves AR(b) = c
                for (lo, hi) in cs.sets[h + 1], b in (lo, hi)
                    isfinite(b) || continue
                    @test LocalProjections._ar_stat(forms[h + 1], b) ≈ c rtol = 1.0e-9
                    variant === :wald && @test ARData.direct(r, h, b) ≈ c rtol = 1.0e-9
                end
                @test ARData.gridmismatch(forms[h + 1], c, cs.sets[h + 1]; n = 2001) == 0
                # with one instrument the set contains the IV estimate
                q == 1 && @test cs.lower[h + 1] <= cs.coef[h + 1] <= cs.upper[h + 1]
            end
        end
        # the Wald form is the Wald statistic of a Regress fit of y − b x
        t = artest(r; value = 1.7)
        @test t.stat ≈ [ARData.direct(r, h, 1.7) for h in 0:3] rtol = 1.0e-9
        @test t.df == fill(q, 4)
        # a value is rejected exactly when it is outside the set
        cs = arconfint(r; level = 0.9)
        @test all((t.pvalue .< 0.1) .== .!(cs.lower .<= 1.7 .<= cs.upper))
    end

    # critical values: the pointwise ones squared with one instrument, χ²_q and the
    # fixed-smoothing F otherwise
    @test LocalProjections._ar_critical_value(HC1(), 0.95, 1) ≈
        LocalProjections.critical_value(HC1(), 0.95)^2
    @test LocalProjections._ar_critical_value(EWC(8), 0.9, 1) ≈
        LocalProjections.critical_value(EWC(8), 0.9)^2
    @test LocalProjections._ar_critical_value(HC1(), 0.95, 3) ≈ quantile(Chisq(3), 0.95)
    @test LocalProjections._ar_pvalue(EWC(8), LocalProjections._ar_critical_value(EWC(8), 0.9, 2), 2) ≈ 0.1
    @test_throws "B ≥ 3" LocalProjections._ar_critical_value(EWC(2), 0.9, 3)

    # the two root finders agree with one instrument
    r = lpiv(TSLS(), just, d; horizon = 1) + vcov(Bartlett(4))
    form = LocalProjections._ar_forms(r, :x, :wald)[1][2]
    @test sort(LocalProjections._ar_roots_qep(form, 2.7)) ≈
        sort(LocalProjections._ar_roots_quadratic(form, 2.7)) rtol = 1.0e-10

    # the set does not depend on the units of the data, nor on the IV estimator
    scaled = merge(d, (; y = 1.0e4 .* d.y, x = 1.0e-3 .* d.x))
    rs = lpiv(TSLS(), over, scaled; horizon = 2) + vcov(Bartlett(4))
    ru = lpiv(TSLS(), over, d; horizon = 2) + vcov(Bartlett(4))
    @test arconfint(rs).lower ≈ 1.0e7 .* arconfint(ru).lower rtol = 1.0e-8
    @test arconfint(rs).upper ≈ 1.0e7 .* arconfint(ru).upper rtol = 1.0e-8
    rl = lpiv(LIML(), over, d; horizon = 2) + vcov(Bartlett(4))
    @test arconfint(rl).lower ≈ arconfint(ru).lower rtol = 1.0e-8
    @test arconfint(rl; variant = :lm).upper ≈ arconfint(ru; variant = :lm).upper rtol = 1.0e-8
end

@testitem "Anderson–Rubin sets with weak instruments" tags = [:ar] setup = [ARData] begin
    using LocalProjections, Test
    using CovarianceMatrices: Bartlett
    using LinearAlgebra: dot

    shapes = Symbol[]
    for seed in 1:25, (f, p1, p2) in (
                (@formula(leads(y) ~ (x ~ z1) + w), 0.08, 0.0),
                (@formula(leads(y) ~ (x ~ z1 + z2) + w), 0.08, 0.06),
            ), variant in (:wald, :lm)
        d = ARData.simulate(seed, 200; pi1 = p1, pi2 = p2)
        r = lpiv(TSLS(), f, d; horizon = 1) + vcov(Bartlett(3))
        cs = arconfint(r; level = 0.9, variant)
        forms, e = LocalProjections._ar_forms(r, :x, variant)
        for h in 0:1
            form, pieces = forms[h + 1], cs.sets[h + 1]
            c = LocalProjections._ar_critical_value(e, 0.9, cs.df[h + 1])
            @test ARData.gridmismatch(form, c, pieces; n = 4001) == 0
            # bounded exactly when the first-stage statistic exceeds the critical value
            firststage = dot(form.dx, form.Vxx \ form.dx)
            @test (firststage > c) == (cs.shape[h + 1] in (:interval, :union, :empty))
            @test (cs.lower[h + 1], cs.upper[h + 1]) === LocalProjections._ar_hull(pieces)
            push!(shapes, cs.shape[h + 1])
        end
    end
    @test :interval in shapes
    @test :line in shapes
    @test :rays in shapes

    # the smallest interval containing an unbounded set is the whole line
    @test LocalProjections._ar_hull([(-Inf, -1.0), (2.0, Inf)]) === (-Inf, Inf)
    @test LocalProjections._ar_shape([(-Inf, -1.0), (2.0, Inf)]) === :rays
    @test LocalProjections._ar_shape([(-Inf, Inf)]) === :line
    @test LocalProjections._ar_shape([(0.0, 1.0), (2.0, 3.0)]) === :union
    @test LocalProjections._ar_shape(NTuple{2, Float64}[]) === :empty
    @test isequal(LocalProjections._ar_hull(NTuple{2, Float64}[]), (NaN, NaN))
    @test LocalProjections._ar_set_string([(-Inf, -1.0), (2.0, Inf)]) == "(-∞, -1.0] ∪ [2.0, ∞)"
    @test LocalProjections._ar_set_string(NTuple{2, Float64}[]) == "∅"

    # an instrument that enters the response directly: the overidentified set is empty
    d = ARData.simulate(3, 600; pi1 = 0.6, pi2 = 0.6)
    bad = merge(d, (; y = d.y .+ 3.0 .* d.z2))
    r = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1 + z2) + w), bad; horizon = 0)
    cs = arconfint(r)
    @test cs.shape == [:empty]
    @test isnan(cs.lower[1]) && isnan(cs.upper[1])
    # a band cannot show such a set: the bounds are NaN (infinite for an unbounded
    # set), with a warning that names the horizons
    s = @test_logs (:warn, r"unbounded or empty at horizon 0:") summarize(r; bands = :ar)
    @test isnan(s.lower[1]) && isnan(s.upper[1])
    weak = ARData.simulate(8, 200; pi1 = 0.0)
    rw = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1) + w), weak; horizon = 1) + vcov(Bartlett(3))
    @test arconfint(rw; level = 0.68).shape == [:line, :line]
    sw = @test_logs (:warn, r"at horizons 0, 1:") summarize(rw; level = 0.68, bands = :ar)
    @test sw.lower == [-Inf, -Inf] && sw.upper == [Inf, Inf]
    @test_logs (:warn, r"at horizons 0, 1:") as_irf_result(rw; coverage = [0.68], bands = :arlm)
end

@testitem "Anderson–Rubin bands in summarize and as_irf_result" tags = [:ar] setup = [ARData] begin
    using LocalProjections, Test, Tables
    using CovarianceMatrices: Bartlett

    d = ARData.simulate(11, 300; pi1 = 0.5)
    r = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1) + w + lags(y, 2)), d; horizon = 4) +
        vcov(Bartlett(4))
    cs, cl = arconfint(r; level = 0.9), arconfint(r; level = 0.9, variant = :lm)
    s = summarize(r; level = 0.9, bands = :ar)
    @test s.lower == cs.lower && s.upper == cs.upper
    @test s.coef == cs.coef == coefpath(r)
    @test s.se == stderror(r)
    sl = summarize(r; level = 0.9, bands = :arlm)
    @test sl.lower == cl.lower && sl.upper == cl.upper
    @test summarize(r, Bartlett(4); level = 0.9, bands = :ar).lower == cs.lower
    @test arconfint(r, Bartlett(2); level = 0.9).lower ==
        arconfint(r + vcov(Bartlett(2)); level = 0.9).lower
    @test artest(r, Bartlett(2)).stat == artest(r + vcov(Bartlett(2))).stat

    # a negative scale swaps the bounds
    sn = summarize(r; level = 0.9, bands = :ar, scale = -2)
    @test sn.lower ≈ -2 .* cs.upper && sn.upper ≈ -2 .* cs.lower

    # nested in the level, and close to the usual band with a strong instrument
    c95 = arconfint(r; level = 0.95)
    @test all(c95.lower .<= cs.lower) && all(cs.upper .<= c95.upper)
    strong = ARData.simulate(5, 2000; pi1 = 2.0)
    rs = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1) + w), strong; horizon = 1)
    @test arconfint(rs).lower ≈ summarize(rs).lower rtol = 0.05
    @test arconfint(rs).upper ≈ summarize(rs).upper rtol = 0.05

    irf = as_irf_result(r; coverage = [0.68, 0.9], bands = :ar)
    @test irf.metadata.bands === :ar
    @test vec(irf.upper[2]) == cs.upper
    @test as_irf_result(r; coverage = [0.9], bands = :arlm).metadata.bands === :arlm
    @test !haskey(as_irf_result(r; coverage = [0.9]).metadata, :bands)

    # Tables.jl interface and display
    @test Tables.istable(cs)
    cols = Tables.columns(cs)
    @test keys(cols) == (:horizon, :coef, :lower, :upper, :shape)
    @test cols.horizon == 0:4 && cols.shape == fill(:interval, 5)
    t = artest(r; value = 2)
    @test keys(Tables.columns(t)) == (:horizon, :value, :stat, :df, :pvalue)
    @test t.value == fill(2.0, 5)
    @test artest(r; value = 2.0:6.0).value == 2.0:6.0
    @test occursin("ARConfidenceSet(response=y, term=x", sprint(show, cs))
    @test occursin("90% Anderson–Rubin set", sprint(show, MIME"text/plain"(), cs))
    @test occursin("score form", sprint(show, MIME"text/plain"(), cl))
    @test occursin("ARTest(term=x", sprint(show, t))
    @test occursin("H0: x = 2.0", sprint(show, MIME"text/plain"(), t))
end

@testitem "Anderson–Rubin: exact horizons" tags = [:ar] setup = [ARData] begin
    using LocalProjections, Test
    using CovarianceMatrices: Bartlett

    # the response is the instrumented regressor: horizon 0 is exact
    d = ARData.simulate(8, 300; pi1 = 0.6)
    r = lpiv(TSLS(), @formula(leads(x) ~ (x ~ z1) + w), d; horizon = 2)
    @test r.h0_identity !== nothing
    for variant in (:wald, :lm)
        cs = arconfint(r; variant)
        @test cs.sets[1] == [(1.0, 1.0)] && cs.shape[1] === :interval
        t = artest(r; variant)
        @test isnan(t.stat[1]) && isnan(t.pvalue[1]) && !isnan(t.stat[2])
    end
    @test summarize(r; bands = :ar).lower[1] == 1.0

    # the instrument is the regressor (Blanchard–Perotti at h = 0): 2SLS is OLS, and
    # the Wald-form set is the usual interval
    rz = ARData.ramey_zubairy()
    bp = lpiv(
        TSLS(), @formula(cumul(y) ~ (cumul(g) ~ bp) + lags(y, 4) + lags(g, 4)), rz;
        horizon = 2
    ) + vcov(Bartlett(6))
    cs, s = arconfint(bp), summarize(bp)
    @test cs.lower[1] ≈ s.lower[1] rtol = 1.0e-8
    @test cs.upper[1] ≈ s.upper[1] rtol = 1.0e-8
    @test !(cs.lower[2] ≈ s.lower[2])
    t = artest(bp; value = 0.3)
    @test t.stat[1] ≈ ((s.coef[1] - 0.3) / s.se[1])^2 rtol = 1.0e-8
    # the score form puts the regressor's moments under the null in the variance
    tl = artest(bp; value = s.coef[1], variant = :lm)
    @test tl.stat[1] < 1.0e-12
    @test arconfint(bp; variant = :lm).shape[1] === :interval

    # state dependence with the same shock: both regimes are exact first stages
    bps = lpiv(
        TSLS(), @formula(cumul(y) ~ (cumul(g) ~ bp) + lags(y, 4) + lags(g, 4)), rz;
        horizon = 1, state = :slack
    ) + vcov(Bartlett(6))
    for term in (Symbol("cumul(g)_slack0"), Symbol("cumul(g)_slack1"))
        regime, usual = arconfint(bps; term), summarize(bps; term)
        @test regime.lower[1] ≈ usual.lower[1] rtol = 1.0e-8
        @test regime.upper[1] ≈ usual.upper[1] rtol = 1.0e-8
    end

    # a second instrument next to the regressor itself: one more degree of freedom,
    # and a bounded set (or none) since the first stage is exact
    two = lpiv(
        TSLS(),
        @formula(cumul(y) ~ (cumul(g) ~ newsy + bp) + lags(newsy, 4) + lags(y, 4) + lags(g, 4)),
        rz; horizon = 1
    ) + vcov(Bartlett(6))
    cs = arconfint(two)
    @test cs.df == [2, 2]
    @test cs.shape[1] in (:interval, :empty)
    form = LocalProjections._ar_forms(two, Symbol("cumul(g)"), :wald)[1][1]
    @test iszero(form.Vxx) && form.dx == [1.0, 0.0]
    @test ARData.gridmismatch(form, 5.991464547107979, cs.sets[1]; lo = -5.0, hi = 5.0) == 0
    @test artest(two; variant = :lm).df == [2, 2]
end

@testitem "Anderson–Rubin: panels, fixed effects and clusters" tags = [:ar] begin
    using LocalProjections, Test
    using StableRNGs: StableRNG
    using Regress: Regress
    using StatsBase: coef, vcov
    using CovarianceMatrices: Bartlett, CR1, DriscollKraay

    rng = StableRNG(1)
    N, T = 8, 40
    id, t = repeat(1:N, inner = T), repeat(1:T, N)
    z, u = randn(rng, N * T), randn(rng, N * T)
    x = 0.5 .* z .+ 0.5 .* u .+ 0.1 .* id
    y = 1.0 .+ 2.0 .* x .+ u
    # the last unit has one usable row: a singleton group, which Regress drops
    zs = Vector{Union{Missing, Float64}}(z)
    zs[(7T + 2):end] .= missing
    single, full = (; id, t, y, x, z = zs), (; id, t, y, x, z)
    f = @formula(leads(y) ~ (x ~ z) + fe(id))

    # Regress fit of y − b x on the instrument, fixed effects absorbed
    function direct(d, r, h, b, est)
        rows = findall(r.rows[h + 1])
        ids = d.id[rows]
        fit = Regress.ols(
            reshape(Float64.(d.z[rows]), :, 1), d.y[rows .+ h] .- b .* d.x[rows]; fe = ids
        ) + vcov(est(rows, ids))
        return coef(fit)[1]^2 / vcov(fit)[1, 1]
    end
    # the score form by hand: within transformation, sums of the moments by unit
    function score(d, r, h, b)
        rows = findall(r.rows[h + 1])
        ids = d.id[rows]
        keep = [count(==(i), ids) > 1 for i in ids]
        rows, ids = rows[keep], ids[keep]
        within(v) = v .- [sum(v[ids .== i]) / count(==(i), ids) for i in ids]
        g = within(Float64.(d.z[rows])) .* within(d.y[rows .+ h] .- b .* d.x[rows])
        return sum(g)^2 / sum(sum(g[ids .== i])^2 for i in unique(ids))
    end

    # clustered by unit (the panel default), with a singleton dropped at every horizon
    r = lpiv(TSLS(), f, single; horizon = 2, unit = :id, time = :t)
    @test !all(horizonmodel(r, 0).esample)
    @test artest(r; value = 1.5).stat ≈
        [direct(single, r, h, 1.5, (rows, ids) -> CR1(ids)) for h in 0:2] rtol = 1.0e-9
    @test artest(r; value = 1.5, variant = :lm).stat ≈
        [score(single, r, h, 1.5) for h in 0:2] rtol = 1.0e-9
    cs = arconfint(r)
    @test all(cs.lower .<= coefpath(r) .<= cs.upper)

    # Driscoll–Kraay
    dk = lpiv(TSLS(), f, full; horizon = 2, unit = :id, time = :t) +
        vcov(DriscollKraay(Bartlett(2); tis = :t, iis = :id))
    @test artest(dk; value = 1.5).stat ≈ [
        direct(full, dk, h, 1.5, (rows, ids) -> DriscollKraay(Bartlett(2), full.t[rows], ids))
            for h in 0:2
    ] rtol = 1.0e-9
    @test all(isfinite, artest(dk; value = 1.5, variant = :lm).stat)
    @test arconfint(dk; variant = :lm).shape == fill(:interval, 3)
end

@testitem "Anderson–Rubin: what is not supported" tags = [:ar] setup = [ARData] begin
    using LocalProjections, Test
    using CovarianceMatrices: Bartlett, EWC

    d = ARData.simulate(2, 200; pi1 = 0.5, pi2 = 0.5)
    r = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1) + w), d; horizon = 2)

    # OLS projections
    o = lp(@formula(leads(y) ~ x + w), d; horizon = 2)
    @test_throws "instrumental-variables local projections" arconfint(o)
    @test_throws "instrumental-variables local projections" artest(o)
    @test_throws "instrumental-variables local projections" summarize(o; bands = :ar)
    @test_throws "instrumental-variables local projections" arconfint(o, Bartlett(2))

    # a term that is not instrumented, or not in the model
    @test_throws "`w` is not instrumented" arconfint(r; term = :w)
    @test_throws "not present in model" artest(r; term = :nope)

    # several endogenous regressors
    d2 = merge(d, (; x2 = d.z2 .+ 0.5 .* d.w .+ 0.3 .* d.x))
    r2 = lpiv(TSLS(), @formula(leads(y) ~ (x + x2 ~ z1 + z2) + w), d2; horizon = 1)
    @test_throws "one endogenous regressor" arconfint(r2)
    @test_throws "one endogenous regressor" summarize(r2; bands = :arlm)

    # arguments
    @test_throws "`variant` must be :wald or :lm" arconfint(r; variant = :md)
    @test_throws "`level` must lie strictly between 0 and 1" arconfint(r; level = 1)
    @test_throws "`value` has 2 elements" artest(r; value = [0.0, 1.0])
    @test_throws "`bands` must be :pointwise, :supt, :ar or :arlm" summarize(r; bands = :wald)

    # EWC() chooses B per regression: one B is needed for the critical value
    @test_throws "EWC(ewc_bandwidth(lp))" arconfint(r, EWC())
    @test arconfint(r, EWC(ewc_bandwidth(r))) isa ARConfidenceSet
end
