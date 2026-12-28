# Exact linear algebra over the rationals, and the bridge from polynomials to
# coefficient vectors.
#
# The trial bases have rational coefficients in the reference coordinates, so
# every row reduction here is over the rationals. Only the right-hand sides
# carry the distortion parameters, and they are never divided by.

"""Row echelon form of `A`, with the pivot columns."""
function rref(A::Matrix{Rational{BigInt}})
    M = copy(A)
    m, n = size(M)
    pivots = Int[]
    r = 1
    for c in 1:n
        r > m && break
        p = findfirst(i -> !iszero(M[i, c]), r:m)
        p === nothing && continue
        p += r - 1
        M[r, :], M[p, :] = M[p, :], M[r, :]
        M[r, :] ./= M[r, c]
        for i in 1:m
            i == r && continue
            iszero(M[i, c]) && continue
            M[i, :] .-= M[i, c] .* M[r, :]
        end
        push!(pivots, c)
        r += 1
    end
    return M, pivots
end

"""Basis of the null space of `A`, as the columns of the returned matrix."""
function nullspace_exact(A::Matrix{Rational{BigInt}})
    m, n = size(A)
    R, pivots = rref(A)
    free = setdiff(1:n, pivots)
    N = zeros(Rational{BigInt}, n, length(free))
    for (k, f) in enumerate(free)
        N[f, k] = 1
        for (i, p) in enumerate(pivots)
            N[p, k] = -R[i, f]
        end
    end
    return N
end

"""Intersection of the column spaces of `A` and `B`."""
function column_intersection(A::Matrix{Rational{BigInt}}, B::Matrix{Rational{BigInt}})
    size(A, 2) == 0 && return A
    size(B, 2) == 0 && return B
    M = hcat(A, -B)
    N = nullspace_exact(M)
    size(N, 2) == 0 && return zeros(Rational{BigInt}, size(A, 1), 0)
    V = A * N[1:size(A, 2), :]
    keep = unique_columns(V)
    return V[:, keep]
end

"""Indices of a maximal independent subset of the columns of `V`."""
function unique_columns(V::Matrix{Rational{BigInt}})
    _, pivots = rref(copy(V))
    return pivots
end

"""Exponent of `name` in a term."""
expo_of(e::Expo, name::Symbol) = e[varid(name)]

"""
    collect_in(p, names)

Group `p` by the monomials in `names`. Returns a vector of
`(exponents, coefficient)`, the coefficient being a polynomial in the
remaining variables.
"""
function collect_in(p::Poly, names)
    ids = [varid(s) for s in names]
    out = Dict{Vector{Int},Poly}()
    for (e, c) in p.terms
        key = [e[i] for i in ids]
        rest = copy(e)
        for i in ids
            rest[i] = 0
        end
        acc = get(out, key, Poly())
        out[key] = acc + Poly(Dict(rest => c))
    end
    return sort(collect(out); by = first)
end

"""Rational coefficient of the `names`-monomial `key` in `p`; errors if it is not rational."""
function rational_coefficient(p::Poly, names, key::Vector{Int})
    for (k, c) in collect_in(p, names)
        k == key && return rational_value(c)
    end
    return zero(Rational{BigInt})
end

"""Polynomial coefficient of the `names`-monomial `key` in `p`."""
function poly_coefficient(p::Poly, names, key::Vector{Int})
    for (k, c) in collect_in(p, names)
        k == key && return c
    end
    return Poly()
end

"""Every `names`-monomial occurring in any of `ps`."""
function monomial_keys(ps, names)
    s = Set{Vector{Int}}()
    for p in ps, (k, _) in collect_in(p, names)
        push!(s, k)
    end
    return sort(collect(s))
end

"""The monomial `names .^ key` as a polynomial."""
function key_monomial(names, key::Vector{Int})
    p = Poly(1)
    for (s, k) in zip(names, key)
        k == 0 && continue
        p = p * variable(s, k)
    end
    return p
end

"""Simultaneous substitution of several variables."""
function substitute_simul(p::Poly, subs::Dict{Symbol,Poly})
    out = Poly()
    names = collect(keys(subs))
    ids = [varid(s) for s in names]
    for (e, c) in p.terms
        rest = copy(e)
        for i in ids
            rest[i] = 0
        end
        term = Poly(Dict(rest => c))
        for (s, i) in zip(names, ids)
            e[i] == 0 && continue
            e[i] < 0 && error("cannot substitute into a negative power")
            term = term * subs[s]^e[i]
        end
        out = out + term
    end
    return out
end
