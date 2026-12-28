# Selection rules for the off-diagonal entries.
#
# Equivariance is powerless on the diagonal: setting i = j in
# `G(γ(p)) = M G(p) Mᵀ` gives a factor `ε_i² = 1`, so the entry is merely
# invariant and any invariant is allowed. Off the diagonal the same identity
# carries `ε_i ε_j`, which can be `-1`, and the entry is then anti-invariant.
# That constrains the admissible terms; it does not force their coefficients
# to be nonzero.

"""`ε_i ε_j` when the symmetry acts diagonally on the named monomials, else `nothing`."""
function parity_signature(i::AbstractString, j::AbstractString, names, sym::Symmetry)
    M = monomial_matrix(sym, names)
    a = findfirst(==(i), names)
    b = findfirst(==(j), names)
    for k in eachindex(names)
        k == a || iszero(M[a, k]) || return nothing
        k == b || iszero(M[b, k]) || return nothing
    end
    return M[a, a] * M[b, b]
end

"""Constraints on `G_ij` from equivariance, one per compatible symmetry."""
function selection_rules(i::AbstractString, j::AbstractString, names, fam::MapFamily)
    out = Tuple{String,Dict{Symbol,Poly},Rational{BigInt}}[]
    for sym in GENERATORS
        sub = param_substitution(fam, sym)
        sub === nothing && continue
        eps = parity_signature(i, j, names, sym)
        eps === nothing && continue
        push!(out, (sym.name, sub, eps))
    end
    return out
end

"""Monomials of total degree `d` in `params`."""
function degree_basis(params, d::Integer)
    out = Poly[]
    n = length(params)
    function rec(k, left, acc)
        if k > n
            left == 0 && push!(out, acc)
            return
        end
        for e in 0:left
            rec(k + 1, left - e, acc * variable(params[k], e))
        end
    end
    rec(1, d, Poly(1))
    return out
end

"""
    admissible_space(rules, params, d)

Degree-`d` forms compatible with every selection rule. The constraint is on
the polynomial, not on its monomials: the admissible set is the simultaneous
eigenspace of the substitutions with the prescribed signs, and is typically
spanned by combinations such as `c_b² - c_t²` rather than by single monomials.
"""
function admissible_space(rules, params, d::Integer)
    basis = degree_basis(params, d)
    isempty(basis) && return Poly[]
    keys_ = monomial_keys(basis, params)
    coord(p) = Rational{BigInt}[rational_coefficient(p, params, k) for k in keys_]
    n = length(basis)
    cur = Matrix{Rational{BigInt}}(I, n, n)
    for (_, sub, eps) in rules
        A = zeros(Rational{BigInt}, length(keys_), n)
        for (k, b) in enumerate(basis)
            A[:, k] = coord(substitute_simul(b, sub))
        end
        B = zeros(Rational{BigInt}, length(keys_), n)
        for (k, b) in enumerate(basis)
            B[:, k] = coord(b)
        end
        K = nullspace_exact(A - eps * B)
        size(K, 2) == 0 && return Poly[]
        cur = column_intersection(K, cur)
        size(cur, 2) == 0 && return Poly[]
    end
    forms = Poly[]
    for c in eachcol(cur)
        p = Poly()
        for k in 1:n
            iszero(c[k]) || (p = p + c[k] * basis[k])
        end
        iszero(p) || push!(forms, p)
    end
    return forms
end

"""Lowest total degree the selection rules permit for `G_ij`."""
function predicted_leading_degree(i::AbstractString, j::AbstractString, names,
        fam::MapFamily; max_degree::Integer=4, min_degree::Integer=0)
    rules = selection_rules(i, j, names, fam)
    for d in min_degree:max_degree
        forms = admissible_space(rules, fam.params, d)
        isempty(forms) || return (d, rules, forms)
    end
    return (nothing, rules, Poly[])
end
