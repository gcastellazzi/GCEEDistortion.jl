# Exact multivariate polynomials over the rationals, with the few operations
# the channel algebra needs: differentiation, substitution, truncation by
# degree in the distortion parameters, inversion as a truncated series, and
# exact integration over the reference cube.
#
# This replaces the symbolic package of the Python prototype. Every published
# channel is a Taylor coefficient in the distortion parameters, so the only
# non-polynomial step is `1/\det J`, and that is a geometric series once the
# parameter-free part of `\det J` is divided out. Exponents may be negative,
# which is how the element size `h` is inverted.

const MAXVARS = 48

const VARNAMES = Symbol[]
const VARINDEX = Dict{Symbol,Int}()

"""Index of `name`, registering it on first use."""
function varid(name::Symbol)
    get!(VARINDEX, name) do
        push!(VARNAMES, name)
        length(VARNAMES) > MAXVARS && error("too many variables")
        length(VARNAMES)
    end
end

const Expo = Vector{Int}
zeroexp() = zeros(Int, MAXVARS)

"""Sparse polynomial: exponent tuple to rational coefficient."""
struct Poly
    terms::Dict{Expo,Rational{BigInt}}
end

Poly() = Poly(Dict{Expo,Rational{BigInt}}())

"""Constant polynomial."""
function Poly(c::Union{Integer,Rational})
    q = Rational{BigInt}(c)
    return iszero(q) ? Poly() : Poly(Dict(zeroexp() => q))
end

"""The variable `name` to the power `k`."""
function variable(name::Symbol, k::Integer=1)
    i = varid(name)
    e = zeroexp(); e[i] = Int(k)
    return Poly(Dict(e => Rational{BigInt}(1)))
end

Base.iszero(p::Poly) = isempty(p.terms)
Base.zero(::Type{Poly}) = Poly()
Base.one(::Type{Poly}) = Poly(1)
Base.copy(p::Poly) = Poly(copy(p.terms))

"""Drop zero coefficients."""
function prune!(p::Poly)
    for (e, c) in p.terms
        iszero(c) && delete!(p.terms, e)
    end
    return p
end

function Base.:+(a::Poly, b::Poly)
    t = copy(a.terms)
    for (e, c) in b.terms
        t[e] = get(t, e, zero(Rational{BigInt})) + c
    end
    return prune!(Poly(t))
end

Base.:-(a::Poly) = Poly(Dict(e => -c for (e, c) in a.terms))
Base.:-(a::Poly, b::Poly) = a + (-b)

function Base.:*(a::Poly, b::Poly)
    t = Dict{Expo,Rational{BigInt}}()
    for (ea, ca) in a.terms, (eb, cb) in b.terms
        e = ea .+ eb
        t[e] = get(t, e, zero(Rational{BigInt})) + ca * cb
    end
    return prune!(Poly(t))
end

Base.:*(c::Union{Integer,Rational}, p::Poly) = Poly(c) * p
Base.:*(p::Poly, c::Union{Integer,Rational}) = p * Poly(c)
Base.:+(c::Union{Integer,Rational}, p::Poly) = Poly(c) + p
Base.:+(p::Poly, c::Union{Integer,Rational}) = p + Poly(c)
Base.:-(c::Union{Integer,Rational}, p::Poly) = Poly(c) - p
Base.:-(p::Poly, c::Union{Integer,Rational}) = p - Poly(c)
Base.:/(p::Poly, c::Union{Integer,Rational}) = p * (1 // Rational{BigInt}(c))

function Base.:^(p::Poly, k::Integer)
    k < 0 && error("negative powers need inv_series")
    r = Poly(1)
    for _ in 1:k
        r = r * p
    end
    return r
end

Base.:(==)(a::Poly, b::Poly) = iszero(a - b)

"""Partial derivative with respect to `name`."""
function derivative(p::Poly, name::Symbol)
    i = varid(name)
    t = Dict{Expo,Rational{BigInt}}()
    for (e, c) in p.terms
        e[i] == 0 && continue
        f = copy(e); f[i] -= 1
        t[f] = get(t, f, zero(Rational{BigInt})) + c * e[i]
    end
    return prune!(Poly(t))
end

"""Substitute `name` by the polynomial `q`. Requires a non-negative exponent."""
function substitute(p::Poly, name::Symbol, q::Poly)
    i = varid(name)
    out = Poly()
    for (e, c) in p.terms
        e[i] < 0 && error("cannot substitute into a negative power of $name")
        rest = copy(e); rest[i] = 0
        out = out + Poly(Dict(rest => c)) * q^e[i]
    end
    return out
end

"""Substitute several variables by rational numbers."""
function evaluate(p::Poly, pairs::Pair{Symbol,<:Union{Integer,Rational}}...)
    q = p
    for (name, value) in pairs
        q = substitute(q, name, Poly(value))
    end
    return q
end

"""Total degree of a term in the variables `names`."""
function param_degree(e::Expo, ids::Vector{Int})
    d = 0
    for i in ids
        d += e[i]
    end
    return d
end

"""Drop every term of degree greater than `order` in `params`."""
function truncate_params(p::Poly, params, order::Integer)
    ids = [varid(s) for s in params]
    t = Dict{Expo,Rational{BigInt}}()
    for (e, c) in p.terms
        param_degree(e, ids) <= order && (t[e] = c)
    end
    return Poly(t)
end

"""Keep only the terms of degree exactly `order` in `params`."""
function param_part(p::Poly, params, order::Integer)
    ids = [varid(s) for s in params]
    t = Dict{Expo,Rational{BigInt}}()
    for (e, c) in p.terms
        param_degree(e, ids) == order && (t[e] = c)
    end
    return Poly(t)
end

"""Reciprocal of a single-term polynomial, using negative exponents."""
function inv_monomial(p::Poly)
    length(p.terms) == 1 || error("not a monomial")
    e, c = first(p.terms)
    return Poly(Dict(-e => Base.inv(c)))
end

"""
    inv_series(p, params, order)

`1/p` truncated at degree `order` in `params`. The parameter-free part of `p`
must be a single monomial, which is the case for every Jacobian determinant
here: it is a rational multiple of a power of `h`.
"""
function inv_series(p::Poly, params, order::Integer)
    p0 = param_part(p, params, 0)
    iszero(p0) && error("the parameter-free part of the determinant vanishes")
    ip0 = inv_monomial(p0)
    u = truncate_params(p * ip0 - Poly(1), params, order)
    acc = Poly(1)
    term = Poly(1)
    for _ in 1:order
        term = truncate_params(term * (-u), params, order)
        iszero(term) && break
        acc = acc + term
    end
    return truncate_params(acc * ip0, params, order)
end

"""Exact quotient `p / q`, or `nothing` when the division leaves a remainder."""
function exact_divide(p::Poly, q::Poly, name::Symbol)
    i = varid(name)
    deg(r) = isempty(r.terms) ? -1 : maximum(e[i] for e in keys(r.terms))
    function lead(r, d)
        out = Dict{Expo,Rational{BigInt}}()
        for (e, c) in r.terms
            e[i] == d || continue
            f = copy(e); f[i] = 0
            out[f] = c
        end
        return Poly(out)
    end
    dq = deg(q)
    dq < 0 && error("division by zero")
    lq = lead(q, dq)
    length(lq.terms) == 1 || return nothing
    ilq = inv_monomial(lq)
    rem = copy(p)
    quot = Poly()
    while !iszero(rem) && deg(rem) >= dq
        d = deg(rem)
        factor = lead(rem, d) * ilq * variable(name, d - dq)
        quot = quot + factor
        rem = rem - factor * q
    end
    return iszero(rem) ? quot : nothing
end

"""Integral of `p` over `[-1, 1]` in `name`."""
function integrate_pm1(p::Poly, name::Symbol)
    i = varid(name)
    t = Dict{Expo,Rational{BigInt}}()
    for (e, c) in p.terms
        k = e[i]
        k < 0 && error("cannot integrate a negative power of $name")
        isodd(k) && continue
        f = copy(e); f[i] = 0
        t[f] = get(t, f, zero(Rational{BigInt})) + c * (2 // (k + 1))
    end
    return prune!(Poly(t))
end

"""Integral over the reference cube in the given coordinates."""
function integrate_box(p::Poly, names...)
    q = p
    for name in names
        q = integrate_pm1(q, name)
    end
    return q
end

"""Readable form, for messages and tests."""
function Base.show(io::IO, p::Poly)
    if iszero(p)
        print(io, "0"); return
    end
    parts = String[]
    for e in sort(collect(keys(p.terms)); by = x -> (sum(abs, x), x))
        c = p.terms[e]
        s = string(c)
        for (i, name) in enumerate(VARNAMES)
            e[i] == 0 && continue
            s *= e[i] == 1 ? "*$name" : "*$name^$(e[i])"
        end
        push!(parts, s)
    end
    print(io, join(parts, " + "))
end
