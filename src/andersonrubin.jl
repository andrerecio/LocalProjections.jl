# ============================================================================
# Anderson–Rubin inference for IV local projections: tests and confidence sets
# for the coefficient of the instrumented regressor that stay valid when the
# instruments are weak (Anderson & Rubin 1949; for local projections, Stock &
# Watson 2018 and the `weakiv` step of Ramey & Zubairy's `jordagk_ar.do`).
# ============================================================================

# The reduced form of one horizon, for the excluded instruments only: the
# coefficients `dy` of the response and `dx` of the endogenous regressor on the
# instruments (the exogenous regressors partialled out), and the covariance of the
# instrument coefficients in the regression of `y − b x`,
#
#     V(b) = Vyy − b C + b² Vxx,        C = Vyx + Vxy,
#
# under the covariance estimator of the horizon. The two variants differ in the
# residuals behind `V(b)`: those of that regression (`:wald`), or those of the
# regression without the instruments, as the null hypothesis has it (`:lm`).
struct _ARForm
    dy::Vector{Float64}
    dx::Vector{Float64}
    Vyy::Matrix{Float64}
    C::Matrix{Float64}
    Vxx::Matrix{Float64}
end

# Horizon 0 when the response is a regressor: the coefficient is exact.
struct _ARExact
    value::Float64
end

_ar_df(f::_ARForm) = length(f.dy)
_ar_df(::_ARExact) = 1

# The statistic AR(b) = δ(b)' V(b)⁻¹ δ(b), δ(b) = dy − b dx.
function _ar_stat(f::_ARForm, b::Real)
    d = f.dy .- b .* f.dx
    V = Symmetric(f.Vyy .- b .* f.C .+ b^2 .* f.Vxx)
    return dot(d, V \ d)
end
_ar_stat(::_ARExact, b::Real) = NaN

# The estimator of the three reduced-form regressions of one horizon (`:wald`), given the
# estimator `k` of the horizon's IV model and its covariance matrix `V`. `V(b)` is
# quadratic in `b` only if every regression shares the weights of the estimator, so
# a kernel that selects its bandwidth from the data uses the bandwidth selected for
# the IV model (as upstream's `_moment_estimator` does). Finite-sample corrections
# stay: the regressions are Regress fits.
_ar_estimator(k, V) = k
_ar_estimator(k::HAC, V) = _fixed_bandwidth(k, V)
function _ar_estimator(k::DriscollKraay, V)
    return DriscollKraay(
        _fixed_bandwidth(timekernel(k), V), timeindex(k), unitindex(k);
        correction = CovarianceMatrices.correction(k)
    )
end

function _check_ar(lp::LocalProjectionIV, term::Symbol, variant::Symbol)
    variant in (:wald, :lm) || throw(
        ArgumentError("`variant` must be :wald or :lm (got $(repr(variant)))")
    )
    _term_index(lp, term)
    est = _vcov_estimator(lp)
    est isa Union{HR, Uncorrelated, HAC, EWC, CR, DriscollKraay} || throw(
        ArgumentError(
            "Anderson–Rubin inference supports heteroskedasticity-robust, kernel HAC, " *
                "EWC, clustered and Driscoll–Kraay estimators; " *
                "$(nameof(typeof(est))) chooses its smoothing separately in each " *
                "regression, so the statistic is not available"
        )
    )
    est isa EWC && _ewc_B(est)
    names = lp.endogenous_names
    nregimes = lp.state === nothing ? 1 : 2
    k = findfirst(==(String(term)), names)
    k === nothing && throw(
        ArgumentError(
            "Anderson–Rubin inference is for the coefficient of the instrumented " *
                "regressor ($(join(names, ", "))); `$term` is not instrumented"
        )
    )
    length(names) == nregimes || throw(
        ArgumentError(
            "Anderson–Rubin inference needs one endogenous regressor" *
                (nregimes == 2 ? " per regime" : "") *
                "; the projection has $(length(names) ÷ nregimes). A set for one of " *
                "several endogenous coefficients needs a projection method, which is " *
                "not implemented"
        )
    )
    return est, (lp.state === nothing ? nothing : k)
end

# The matrices of the IV model `m`: the regressors `X`, the instrument matrix
# `Z = [exogenous instruments]`, the response and the fixed-effect groups. Regress
# stores them on the estimation sample, demeaned on the fixed effects (demeaning them
# again changes nothing, and passing the groups keeps the absorbed levels in the
# degrees of freedom). When it dropped singleton groups, the rows are put back at
# their place as zeros, with a group of their own each, so that a regression drops
# them again and a cluster or Driscoll–Kraay estimator, which holds one value per row
# of the horizon, still lines up.
function _ar_data(m::IVMatrixEstimator)
    pe = m.postestimation
    isempty(m.fe_groups) && return pe.X, pe.Z, pe.y, nothing
    all(m.esample) && return pe.X, pe.Z, pe.y, Tuple(m.fe_groups)
    n, kept = length(m.esample), findall(m.esample)
    dropped = findall(!, m.esample)
    X, Z, y = zeros(n, size(pe.X, 2)), zeros(n, size(pe.Z, 2)), zeros(n)
    X[kept, :], Z[kept, :], y[kept] = pe.X, pe.Z, pe.y
    groups = map(m.fe_groups) do g
        full = Vector{Int}(undef, n)
        full[kept] = g
        full[dropped] = maximum(g) .+ (1:length(dropped))
        full
    end
    return X, Z, y, Tuple(groups)
end

# `:wald`: three Regress fits on `Z = [exogenous instruments]`, of `y`, of `x` and, for
# the cross term, of `y − s x`, with `s` balancing the two variances:
# V(s) = Vyy − s C + s² Vxx. Every convention of the estimator is that of Regress.
function _ar_form_wald(m::IVMatrixEstimator, Z, y, x, fe, nexo::Int, h::Integer)
    est = _ar_estimator(m.vcov_estimator, vcov(m))
    reduced(v) = ols(Z, v; has_intercept = m.has_intercept, fe) + vcov(est)
    ry, rx = reduced(y), reduced(x)
    iz = [i for i in (nexo + 1):size(Z, 2) if ry.basis_coef[i]]
    isempty(iz) && throw(
        ArgumentError(
            "no excluded instrument is left at horizon $h after collinear columns " *
                "were dropped"
        )
    )
    block(r) = Matrix{Float64}(vcov(r)[iz, iz])
    dy, dx = coef(ry)[iz], coef(rx)[iz]
    Vyy, Vxx = block(ry), block(rx)
    _ar_check_variances(Vyy, Vxx, h)
    s = sqrt(tr(Vyy) / tr(Vxx))
    C = (Vyy .+ s^2 .* Vxx .- block(reduced(y .- s .* x))) ./ s
    return _ARForm(dy, dx, Vyy, (C .+ C') ./ 2, Vxx)
end

# `:wald` when the regressor is itself the first instrument, `Z[:, nexo + 1]`: its first
# stage fits exactly, so `dx` selects that instrument and V(b) = Vyy whatever `b`. With
# no other instrument the statistic is the squared t-ratio of the regressor, and the
# set the usual interval.
function _ar_form_wald_exact(m::IVMatrixEstimator, Z, y, fe, nexo::Int, h::Integer)
    est = _ar_estimator(m.vcov_estimator, vcov(m))
    ry = ols(Z, y; has_intercept = m.has_intercept, fe) + vcov(est)
    iz = (nexo + 1):size(Z, 2)
    all(view(ry.basis_coef, iz)) || throw(
        ArgumentError("the instruments are collinear with the regressors at horizon $h")
    )
    Vyy = Matrix{Float64}(vcov(ry)[iz, iz])
    tr(Vyy) > 0 || _ar_check_variances(Vyy, Vyy, h)
    q = length(iz)
    dx = zeros(q)
    dx[1] = 1.0
    return _ARForm(coef(ry)[iz], dx, Vyy, zeros(q, q), zeros(q, q))
end

# `:lm`: the score form. With `ỹ`, `x̃` and `Z̃` the response, the regressor and the
# instruments after the exogenous regressors are partialled out, the moments of the
# null hypothesis are `Z̃_t (ỹ_t − b x̃_t)`, and
#
#     V(b) = (Z̃'Z̃)⁻¹ S(b) (Z̃'Z̃)⁻¹,   S(b) = Syy − b (Syx + Sxy) + b² Sxx,
#
# with `S` the long-run covariance of the stacked moments `[Z̃_t ỹ_t, Z̃_t x̃_t]`
# under the estimator, not demeaned and without finite-sample corrections
# (`_moment_estimator`), as `weakiv` computes it with `avar`.
function _ar_form_lm(m::IVMatrixEstimator, Z, y, x, nexo::Int, h::Integer)
    W, Zx = Z[:, 1:nexo], Z[:, (nexo + 1):end]
    q = size(Zx, 2)
    q > 0 || throw(ArgumentError("no excluded instrument is left at horizon $h"))
    F = nexo == 0 ? nothing : qr(W)
    partial(v) = F === nothing ? v : v .- W * (F \ v)
    yt, xt, Zt = partial(y), partial(x), partial(Zx)
    ZZ = Symmetric(Zt' * Zt)
    dy, dx = ZZ \ (Zt' * yt), ZZ \ (Zt' * xt)
    est = m.vcov_estimator
    if est isa Uncorrelated
        n = count(m.esample)
        S = [dot(yt, yt) dot(yt, xt); dot(xt, yt) dot(xt, xt)] ./ n
        Syy, Syx, Sxx = S[1, 1] .* ZZ, S[1, 2] .* ZZ, S[2, 2] .* ZZ
    else
        k = _moment_estimator(est, vcov(m))
        S = Matrix{Float64}(
            parent(aVar(k, hcat(Zt .* yt, Zt .* xt); demean = false, scale = false))
        )
        Syy, Syx, Sxx = S[1:q, 1:q], S[1:q, (q + 1):end], S[(q + 1):end, (q + 1):end]
    end
    sandwich(A) = (B = ZZ \ Matrix{Float64}(A); Matrix{Float64}((ZZ \ B')'))
    Vyy, Vxx, Vyx = sandwich(Syy), sandwich(Sxx), sandwich(Syx)
    _ar_check_variances(Vyy, Vxx, h)
    return _ARForm(dy, dx, (Vyy .+ Vyy') ./ 2, Vyx .+ Vyx', (Vxx .+ Vxx') ./ 2)
end

function _ar_check_variances(Vyy, Vxx, h::Integer)
    (tr(Vyy) > 0 && tr(Vxx) > 0) || throw(
        ArgumentError(
            "the reduced form of horizon $h fits exactly (zero variance), so the " *
                "Anderson–Rubin statistic is undefined"
        )
    )
    return nothing
end

# The reduced form of horizon `h` for `term`, the instrumented regressor (of regime
# `regime` in a state-dependent projection, `nothing` otherwise).
function _ar_form(lp::LocalProjectionIV, term::Symbol, regime, h::Integer, variant::Symbol)
    j = _term_index(lp, term)
    if h == 0 && lp.h0_identity !== nothing
        return _ARExact(j in _h0_identity_columns(lp) ? 1.0 : 0.0)
    end
    model = horizonmodel(lp, h)
    if _no_first_stage(lp, h)
        # The instruments explain the regressor exactly and Regress treats it as
        # exogenous, keeping in `Z` the instruments that are not collinear with it: the
        # regressor is its own instrument, next to those.
        model.basis_coef[j] || throw(
            ArgumentError(
                "$term is collinear with the other regressors at horizon $h and was dropped"
            )
        )
        X, Z, y, fe = _ar_data(model)
        col = count(view(model.basis_coef, 1:j))
        others = setdiff(axes(X, 2), col)
        extra = Z[:, (size(X, 2) + 1):end]
        (lp.state === nothing || isempty(extra)) || throw(
            ArgumentError(
                "at horizon $h the instruments explain the endogenous regressors " *
                    "exactly and others are left over; the Anderson–Rubin statistic " *
                    "of one regime is then not available"
            )
        )
        Zown = hcat(X[:, others], X[:, col], extra)
        return variant === :wald ?
            _ar_form_wald_exact(model, Zown, y, fe, length(others), h) :
            _ar_form_lm(model, Zown, y, X[:, col], length(others), h)
    end
    m = regime === nothing ? model : _regime_iv_model(model, regime)
    pe = m.postestimation
    length(pe.endo_cols) == 1 || throw(
        ArgumentError(
            "the model of horizon $h has $(length(pe.endo_cols)) endogenous " *
                "regressors after collinear columns were dropped or recategorized as " *
                "exogenous; Anderson–Rubin inference needs one"
        )
    )
    X, Z, y, fe = _ar_data(m)
    x = X[:, only(pe.endo_cols)]
    # `Z` holds the exogenous columns of `X`, then the excluded instruments
    nexo = size(X, 2) - 1
    return variant === :wald ? _ar_form_wald(m, Z, y, x, fe, nexo, h) :
        _ar_form_lm(m, Z, y, x, nexo, h)
end

function _ar_forms(lp::LocalProjectionIV, term::Symbol, variant::Symbol)
    est, regime = _check_ar(lp, term, variant)
    return [_ar_form(lp, term, regime, h, variant) for h in 0:lp.horizon], est
end

# The critical value of AR(b) with `q` instruments: χ²_q, and for `EWC(B)` the
# fixed-smoothing limit q B / (B − q + 1) · F(q, B − q + 1) of Lazarus, Lewis, Stock
# and Watson (2018), as in `jointtest`. With one instrument both are the square of the
# critical value of the pointwise band (`critical_value`), which is used as it is so
# that an estimator with its own reference distribution carries over.
function _ar_ewc_dof(est::EWC, q::Int)
    B = _ewc_B(est)
    B >= q || throw(
        ArgumentError(
            "the Anderson–Rubin statistic with $q instruments needs EWC(B) with " *
                "B ≥ $q (got B = $B)"
        )
    )
    return B
end

function _ar_critical_value(est, level::Real, q::Int)
    q == 1 && return critical_value(est, level)^2
    if est isa EWC
        B = _ar_ewc_dof(est, q)
        return q * B / (B - q + 1) * quantile(FDist(q, B - q + 1), level)
    end
    return quantile(Chisq(q), level)
end

function _ar_pvalue(est, stat::Real, q::Int)
    isnan(stat) && return NaN
    if est isa EWC
        B = _ar_ewc_dof(est, q)
        return ccdf(FDist(q, B - q + 1), (B - q + 1) / (B * q) * stat)
    end
    return ccdf(Chisq(q), stat)
end

# --------------------------------------------------------------------------
# The set {b : AR(b) ≤ c}
# --------------------------------------------------------------------------

# The real roots of a b² + k b + g = 0.
function _quadratic_roots(a::Real, k::Real, g::Real)
    if a == 0
        return k == 0 ? Float64[] : Float64[-g / k]
    end
    disc = k^2 - 4 * a * g
    disc < 0 && return Float64[]
    # The root formula that avoids cancellation
    w = -(k + copysign(sqrt(disc), k)) / 2
    return w == 0 ? Float64[0.0] : Float64[w / a, g / w]
end

# One instrument: AR(b) = c is a quadratic equation.
function _ar_roots_quadratic(f::_ARForm, c::Real)
    dy, dx = only(f.dy), only(f.dx)
    return _quadratic_roots(
        dx^2 - c * only(f.Vxx), -2 * dy * dx + c * only(f.C), dy^2 - c * only(f.Vyy)
    )
end

# An exact first stage, V(b) = Vyy: a quadratic equation again, with any number of
# instruments.
function _ar_roots_exact(f::_ARForm, c::Real)
    wy, wx = f.Vyy \ f.dy, f.Vyy \ f.dx
    return _quadratic_roots(dot(f.dx, wx), -2 * dot(f.dx, wy), dot(f.dy, wy) - c)
end

# Any number of instruments: AR(b) = c where the bordered matrix
#
#     M(b) = [V(b) δ(b); δ(b)' c] = M0 + b M1 + b² M2
#
# is singular (its determinant is det V(b) · (c − AR(b))), a quadratic eigenvalue
# problem, solved through its companion linearization. `M2` is singular, so two
# eigenvalues are infinite; anything beyond `1e10` is taken as such (the form is
# scaled so that roots are of order one unless the instruments are irrelevant).
# Eigenvalues with a small imaginary part are kept: a spurious root only splits a
# segment, which `_ar_pieces` joins again.
function _ar_roots_qep(f::_ARForm, c::Real)
    q = length(f.dy)
    n = q + 1
    M0 = [f.Vyy f.dy; f.dy' c]
    M1 = [-f.C -f.dx; -f.dx' 0.0]
    M2 = zeros(n, n)
    M2[1:q, 1:q] = f.Vxx
    O, E = zeros(n, n), Matrix{Float64}(I, n, n)
    values = eigvals([O E; -M0 -M1], [E O; O M2])
    return Float64[
        real(v) for v in values if isfinite(v) && abs(real(v)) <= 1.0e10 &&
            abs(imag(v)) <= 1.0e-6 * max(1.0, abs(real(v)))
    ]
end

# The closed intervals (possibly unbounded) on which `inside` holds, given the points
# `roots` where it may change; `b0` is tried when there is none.
function _ar_pieces(inside, roots::Vector{Float64}, b0::Float64)
    r = sort!(unique(roots))
    pieces = NTuple{2, Float64}[]
    if isempty(r)
        inside(b0) && push!(pieces, (-Inf, Inf))
        return pieces
    end
    points = vcat(
        r[1] - max(1.0, abs(r[1])), (r[1:(end - 1)] .+ r[2:end]) ./ 2,
        r[end] + max(1.0, abs(r[end]))
    )
    edges = vcat(-Inf, r, Inf)
    for (i, p) in enumerate(points)
        inside(p) || continue
        lo, hi = edges[i], edges[i + 1]
        if !isempty(pieces) && pieces[end][2] == lo
            pieces[end] = (pieces[end][1], hi)
        else
            push!(pieces, (lo, hi))
        end
    end
    return pieces
end

# The Anderson–Rubin set at critical value `c`, as sorted disjoint closed intervals.
# The form is scaled first (response and regressor to unit variance of their
# instrument coefficients; with an exact first stage, the regressor to unit
# coefficients), so the roots do not depend on the units of the data.
function _ar_set(f::_ARForm, c::Real)
    q = length(f.dy)
    exact = iszero(f.Vxx)
    sy = sqrt(tr(f.Vyy) / q)
    sx = exact ? sqrt(dot(f.dx, f.dx)) : sqrt(tr(f.Vxx) / q)
    g = _ARForm(f.dy ./ sy, f.dx ./ sx, f.Vyy ./ sy^2, f.C ./ (sy * sx), f.Vxx ./ sx^2)
    roots = exact ? _ar_roots_exact(g, c) :
        q == 1 ? _ar_roots_quadratic(g, c) : _ar_roots_qep(g, c)
    dxx = dot(g.dx, g.dx)
    b0 = dxx > 0 ? dot(g.dy, g.dx) / dxx : 0.0
    scale = sy / sx
    pieces = _ar_pieces(b -> _ar_stat(g, b) <= c, roots, b0)
    return [(lo * scale, hi * scale) for (lo, hi) in pieces]
end
_ar_set(f::_ARExact, c::Real) = [(f.value, f.value)]

# The smallest interval containing the set; `NaN` bounds for an empty set.
_ar_hull(pieces) = isempty(pieces) ? (NaN, NaN) : (pieces[1][1], pieces[end][2])

function _ar_shape(pieces)
    isempty(pieces) && return :empty
    lo, hi = _ar_hull(pieces)
    isfinite(lo) && isfinite(hi) && return length(pieces) == 1 ? :interval : :union
    return length(pieces) == 1 && lo == -Inf && hi == Inf ? :line : :rays
end

# Lower and upper bounds of the `bands = :ar` (`variant = :wald`) or `:arlm` (`:lm`)
# band of `_irf_result` at each of `levels`: the hull of the set of each horizon.
function _ar_bounds(lp::LocalProjectionIV, term::Symbol, levels, variant::Symbol)
    forms, est = _ar_forms(lp, term, variant)
    bounds = map(levels) do level
        hulls = [_ar_hull(_ar_set(f, _ar_critical_value(est, level, _ar_df(f)))) for f in forms]
        (first.(hulls), last.(hulls))
    end
    # A band cannot show an unbounded or an empty set, and a plot draws nothing there
    open = [h for h in 0:lp.horizon if any(b -> !isfinite(b[1][h + 1]) || !isfinite(b[2][h + 1]), bounds)]
    isempty(open) || @warn(
        "The Anderson–Rubin set of $term is unbounded or empty at horizon" *
            (length(open) == 1 ? " " : "s ") * join(open, ", ") *
            ": the band has infinite (or NaN) bounds there, which a plot does not draw. " *
            "`arconfint` gives the sets."
    )
    return bounds
end
function _ar_bounds(lp::AbstractLocalProjection, term::Symbol, levels, variant::Symbol)
    return _ar_needs_iv()
end

function _ar_needs_iv()
    throw(
        ArgumentError(
            "Anderson–Rubin inference is for instrumental-variables local projections " *
                "(`lpiv`); in an OLS projection the regressor is its own instrument and " *
                "the usual bands apply"
        )
    )
end

# --------------------------------------------------------------------------
# Confidence sets
# --------------------------------------------------------------------------

"""
    ARConfidenceSet

Anderson–Rubin confidence sets of the coefficient of the instrumented regressor at
each horizon of an IV local projection, built by [`arconfint`](@ref).

# Fields
- `response`, `term`, `level`, `variant` (`:wald` or `:lm`), `estimator` (the
  covariance estimator);
- `horizon`, `coef` (the IV estimates);
- `sets`: for each horizon, the set as sorted disjoint closed intervals
  `(lower, upper)`, with `-Inf`/`Inf` for an unbounded end;
- `lower`, `upper`: the smallest interval containing the set (`NaN` when it is empty);
- `shape`: `:interval` (bounded), `:line` (the whole real line: the instruments are
  too weak to exclude any value), `:rays` (unbounded with a gap,
  ``(-\\infty, a] \\cup [b, \\infty)``), `:empty` (overidentified models only: every
  value is rejected, as is the validity of the instruments), or `:union` (several
  bounded intervals, possible with several instruments);
- `df`: the number of instruments, the degrees of freedom of the statistic.

An `ARConfidenceSet` is a Tables.jl table with one row per horizon and columns
`horizon`, `coef`, `lower`, `upper`, `shape`, so `DataFrame(arconfint(r))` works.
"""
struct ARConfidenceSet
    response::Symbol
    term::Symbol
    level::Float64
    variant::Symbol
    estimator::Any
    horizon::Vector{Int}
    coef::Vector{Float64}
    sets::Vector{Vector{NTuple{2, Float64}}}
    lower::Vector{Float64}
    upper::Vector{Float64}
    shape::Vector{Symbol}
    df::Vector{Int}
end

Tables.istable(::Type{ARConfidenceSet}) = true
Tables.columnaccess(::Type{ARConfidenceSet}) = true

function Tables.columns(s::ARConfidenceSet)
    return (
        horizon = s.horizon, coef = s.coef, lower = s.lower, upper = s.upper, shape = s.shape,
    )
end

function _ar_bound_string(v::Float64)
    return isinf(v) ? (v < 0 ? "-∞" : "∞") : string(round(v; digits = 4))
end

function _ar_set_string(pieces)
    isempty(pieces) && return "∅"
    return join(
        (
            (isinf(lo) ? "(" : "[") * _ar_bound_string(lo) * ", " * _ar_bound_string(hi) *
                (isinf(hi) ? ")" : "]") for (lo, hi) in pieces
        ), " ∪ "
    )
end

function Base.show(io::IO, s::ARConfidenceSet)
    return print(
        io, "ARConfidenceSet(response=$(s.response), term=$(s.term), level=$(s.level), ",
        "variant=$(s.variant), horizon=$(first(s.horizon)):$(last(s.horizon)))"
    )
end

function Base.show(io::IO, ::MIME"text/plain", s::ARConfidenceSet)
    level_pct = round(s.level * 100; digits = 2)
    level_str = isinteger(level_pct) ? string(Int(level_pct)) : string(level_pct)
    return pretty_table(
        io, Any[s.horizon s.coef _ar_set_string.(s.sets)];
        column_labels = ["Horizon", "Coef", "$level_str% Anderson–Rubin set"],
        title = "Response of $(s.response) to $(s.term)" *
            (s.variant === :lm ? " (score form)" : ""),
        formatters = [(v, i, j) -> v isa AbstractFloat ? round(v; digits = 4) : v],
        alignment = [:r, :r, :l],
        table_format = TextTableFormat(borders = text_table_borders__unicode_rounded)
    )
end

"""
    arconfint(lpiv; term = lpiv.shock, level = 0.95, variant = :wald) -> ARConfidenceSet
    arconfint(lpiv, estimator; kwargs...)

Anderson–Rubin confidence sets for the coefficient of the instrumented regressor at
every horizon of an IV local projection. Unlike the band `coef ± c * se` of
[`summarize`](@ref), their coverage does not depend on the strength of the
instruments (Anderson and Rubin 1949; Stock and Watson 2018 recommend them for local
projections with an external instrument).

At horizon ``h``, with response ``y_{t+h}``, endogenous regressor ``x_t``, exogenous
regressors ``w_t`` and ``q`` instruments ``z_t``, the value ``b`` is in the set when
the instruments do not explain ``y_{t+h} - b\\,x_t`` given ``w_t``. The coefficient of
``z_t`` in that regression is ``\\hat\\delta_y - b\\,\\hat\\delta_x``, with
``\\hat\\delta_y`` and ``\\hat\\delta_x`` the reduced-form and first-stage
coefficients, and the statistic is

```math
AR_h(b) = (\\hat\\delta_y - b\\,\\hat\\delta_x)'\\,\\hat V(b)^{-1}\\,
          (\\hat\\delta_y - b\\,\\hat\\delta_x), \\qquad
\\hat V(b) = \\hat V_{yy} - b\\,(\\hat V_{yx} + \\hat V_{xy}) + b^2\\,\\hat V_{xx},
```

where ``\\hat V(b)`` is the covariance of that coefficient under the covariance
estimator stored in `lpiv` (`lpiv + vcov(estimator)`, or the `estimator` argument).
The set is ``\\{b : AR_h(b) \\le c\\}``, with ``c`` the `level` quantile of
``\\chi^2_q``, or for `EWC(B)` of ``\\frac{qB}{B-q+1} F_{q,\\,B-q+1}``. With one
instrument ``c`` is the square of the critical value of the pointwise band
([`critical_value`](@ref)), and the set is found in closed form from a quadratic
inequality; with several, from the roots of ``AR_h(b) = c`` (a quadratic eigenvalue
problem), exactly rather than on a grid.

`variant` chooses the residuals behind ``\\hat V(b)``:

- `:wald` (the default): those of the regression of ``y_{t+h} - b\\,x_t`` on
  ``(w_t, z_t)``, so the statistic is the Wald statistic of ``z_t`` in that regression
  (Chernozhukov and Hansen 2008; Andrews, Stock and Sun 2019), with every convention
  of a Regress.jl fit of it (the factor ``n/(n-K)``, cluster corrections, the absorbed
  fixed effects). Stata's `weakiv ..., md` and the "Anderson–Rubin Wald test" of
  `ivreg2` have no factor ``n/(n-K)``: with a fixed bandwidth their ``\\chi^2`` is
  `n / (n - K)` times this statistic, ``K`` the number of columns of ``(w_t, z_t)``.
- `:lm`: those of the regression on ``w_t`` alone, as the null hypothesis has it,
  which gives the score (Lagrange multiplier) form: ``\\hat V(b)`` is built from the
  long-run covariance of the moments ``\\tilde z_t(\\tilde y_{t+h} - b\\,\\tilde x_t)``
  of the variables with ``w_t`` partialled out, not demeaned and without
  finite-sample corrections (HC0 for HC1–HC5, CR0 for CR1–CR3). This is the default
  of Stata's `weakiv`, which Ramey and Zubairy (2018) use; with a fixed bandwidth
  its statistic is this one, with no factor.

The two variants are equivalent in large samples under the null hypothesis. Away from
it the score form has the larger variance, so its sets are usually wider.

The set need not be an interval (field `shape` of [`ARConfidenceSet`](@ref)). It is
bounded exactly when the first-stage statistic
``\\hat\\delta_x'\\hat V_{xx}^{-1}\\hat\\delta_x`` exceeds ``c``, that is, when the
instruments are significant at the same level; otherwise it is the whole real line
or has two unbounded branches. With one instrument it always contains the IV
estimate, and with a strong instrument it is close to the usual interval. With
several instruments the statistic also tests the overidentifying restrictions, so
the set can be empty.

A HAC kernel that selects its bandwidth from the data uses the bandwidth selected for
the IV model of the horizon, whatever ``b``.

Exact horizons are kept: at ``h = 0`` when the response is a regressor the set is
the point 1 or 0 (see [`coefpath`](@ref)), and where an instrument equals the
regressor (a Blanchard–Perotti shock at ``h = 0``) 2SLS is OLS and the regressor is
its own instrument, with an exact first stage: the `:wald` set is the usual interval,
or with further instruments a bounded set that also tests their exclusion.

Supported: one endogenous regressor, with any number of instruments, any IV
estimator (the set does not depend on it), panels and `fe()`, and
heteroskedasticity-robust, kernel HAC, `EWC(B)`, clustered and Driscoll–Kraay
estimators. In a state-dependent projection `term` is one regime's coefficient and
the set comes from Ramey and Zubairy's one-regime regression (see
[`weakivtest`](@ref)), which is exact for an indicator state.

`summarize`, `plot`, `irfplot` and `as_irf_result` report these sets with
`bands = :ar` (`variant = :wald`) or `bands = :arlm` (`variant = :lm`), as the
smallest interval that contains each: the bounds are infinite where the set is
unbounded and `NaN` where it is empty, with a warning that names those horizons.

# Example
```julia
r = lpiv(TSLS(), @formula(cumul(y) ~ (cumul(g) ~ newsy) + lags(y, 4) + lags(g, 4)), df;
         horizon = 20)
arconfint(r, Bartlett(6); level = 0.90)
arconfint(r, Bartlett(6); level = 0.90, variant = :lm)   # Stata's `weakiv`
summarize(r, Bartlett(6); level = 0.90, bands = :ar)
```

See also [`artest`](@ref).
"""
function arconfint(
        lp::LocalProjectionIV; term::Symbol = lp.shock, level::Real = 0.95,
        variant::Symbol = :wald
    )
    0 < level < 1 || throw(ArgumentError("`level` must lie strictly between 0 and 1"))
    forms, est = _ar_forms(lp, term, variant)
    sets = [_ar_set(f, _ar_critical_value(est, level, _ar_df(f))) for f in forms]
    hulls = _ar_hull.(sets)
    return ARConfidenceSet(
        lp.response, term, Float64(level), variant, est, collect(0:lp.horizon),
        coefpath(lp; term), sets, first.(hulls), last.(hulls), _ar_shape.(sets),
        _ar_df.(forms)
    )
end

function arconfint(
        lp::LocalProjectionIV,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator; kwargs...
    )
    return arconfint(lp + vcov(estimator); kwargs...)
end

arconfint(::AbstractLocalProjection, args...; kwargs...) = _ar_needs_iv()

# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

"""
    ARTest

Anderson–Rubin tests of the coefficient of the instrumented regressor at each
horizon of an IV local projection, built by [`artest`](@ref).

`stat` is the statistic ``AR_h(b)`` at the hypothesized `value`, on the ``\\chi^2``
scale, and `df` the number of instruments. `pvalue` refers to ``\\chi^2_{df}``, and
for an `EWC(B)` estimator to ``F_{df,\\,B-df+1}`` of
``\\frac{B-df+1}{B\\,df}`` `stat`. At an exact horizon 0 (the response is a
regressor) both are `NaN`.

An `ARTest` is a Tables.jl table with one row per horizon and columns `horizon`,
`value`, `stat`, `df`, `pvalue`.
"""
struct ARTest
    term::Symbol
    variant::Symbol
    estimator::Any
    horizon::Vector{Int}
    value::Vector{Float64}
    stat::Vector{Float64}
    df::Vector{Int}
    pvalue::Vector{Float64}
end

Tables.istable(::Type{ARTest}) = true
Tables.columnaccess(::Type{ARTest}) = true

function Tables.columns(t::ARTest)
    return (horizon = t.horizon, value = t.value, stat = t.stat, df = t.df, pvalue = t.pvalue)
end

function Base.show(io::IO, t::ARTest)
    return print(
        io, "ARTest(term=$(t.term), variant=$(t.variant), ",
        "horizon=$(first(t.horizon)):$(last(t.horizon)))"
    )
end

function Base.show(io::IO, ::MIME"text/plain", t::ARTest)
    null = allequal(t.value) ? string(first(t.value)) : "value"
    return pretty_table(
        io, Any[t.horizon t.value t.stat t.df t.pvalue];
        column_labels = ["Horizon", "Value", "AR", "df", "p-value"],
        title = "Anderson–Rubin test" * (t.variant === :lm ? " (score form)" : "") *
            ", H0: $(t.term) = $null",
        formatters = [(v, i, j) -> v isa AbstractFloat ? round(v; digits = 4) : v],
        alignment = [:r, :r, :r, :r, :r],
        table_format = TextTableFormat(borders = text_table_borders__unicode_rounded)
    )
end

"""
    artest(lpiv; term = lpiv.shock, value = 0.0, variant = :wald) -> ARTest
    artest(lpiv, estimator; kwargs...)

Anderson–Rubin test, at every horizon, that the coefficient of the instrumented
regressor equals `value` (a number, or one value per horizon `0:lpiv.horizon`): the
test that the instruments do not enter the regression of ``y_{t+h}`` minus `value`
times the regressor on the exogenous regressors and the instruments. Its size does
not depend on the strength of the instruments. The statistic, its two variants (the
Wald form `:wald` and the score form `:lm`), its covariance estimator and what is
supported are those of [`arconfint`](@ref), whose sets collect the values this test
does not reject.

With `value = 0` and a fixed bandwidth, the `:wald` statistic times `n / (n - K)` is
the "Anderson–Rubin Wald test" ``\\chi^2`` that Stata's `ivreg2` reports with its
first stage (`e(archi2)`), ``K`` the number of exogenous regressors and instruments,
and the `:lm` statistic is `e(ar_chi2)` of `weakiv`.

# Example
```julia
r = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z) + lags(y, 4)), df; horizon = 8)
artest(r, Bartlett(6))               # H₀: no response at each horizon
artest(r, Bartlett(6); value = 1)
```
"""
function artest(
        lp::LocalProjectionIV; term::Symbol = lp.shock, value = 0.0,
        variant::Symbol = :wald
    )
    n = lp.horizon + 1
    b = value isa Real ? fill(Float64(value), n) : collect(Float64, value)
    length(b) == n || throw(
        ArgumentError("`value` has $(length(b)) elements for the $n horizons 0:$(lp.horizon)")
    )
    forms, est = _ar_forms(lp, term, variant)
    stat = [_ar_stat(f, v) for (f, v) in zip(forms, b)]
    df = _ar_df.(forms)
    pvalue = [_ar_pvalue(est, s, q) for (s, q) in zip(stat, df)]
    return ARTest(term, variant, est, collect(0:lp.horizon), b, stat, df, pvalue)
end

function artest(
        lp::LocalProjectionIV,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator; kwargs...
    )
    return artest(lp + vcov(estimator); kwargs...)
end

artest(::AbstractLocalProjection, args...; kwargs...) = _ar_needs_iv()
