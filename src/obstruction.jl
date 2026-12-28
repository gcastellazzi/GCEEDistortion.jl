# The leading obstruction of a channel.
#
# Equivariance confines a channel to the invariant ring of the parameter
# action, but it does not say which invariant appears. The selector is
# elsewhere: expand the pullback of a monomial to a given order in the
# distortion and ask which reference monomials the perturbation generates that
# the element space cannot absorb. The quotient class of the perturbation
# fixes the leading residual, and its coefficient map fixes the leading
# cancellation locus.

"""
    quotient_obstruction(expr, basis)

Coordinates of `[expr]` modulo the span of `basis`, in the reference
coordinates. Row reduction eliminates the whole span, including coupled edge
bubbles; testing individual monomials would wrongly flag a bubble that the
trial space already contains.
"""
function quotient_obstruction(expr::Poly, basis::Vector{Poly})
    keys_ = monomial_keys(vcat(basis, [expr]), (:ξ, :η))
    rows = Rational{BigInt}[rational_coefficient(b, (:ξ, :η), k)
                            for b in basis, k in keys_]
    reduced, pivots = rref(rows)
    remainder = Poly[poly_coefficient(expr, (:ξ, :η), k) for k in keys_]
    for (i, p) in enumerate(pivots)
        coef = remainder[p]
        iszero(coef) && continue
        for j in eachindex(keys_)
            iszero(reduced[i, j]) && continue
            remainder[j] = remainder[j] - reduced[i, j] * coef
        end
    end
    out = Pair{Poly,Poly}[]
    for (k, c) in zip(keys_, remainder)
        iszero(c) || push!(out, key_monomial((:ξ, :η), k) => c)
    end
    return out
end

"""
    leading_obstruction(name, space, fam; order=1)

Quotient coordinates of the homogeneous term of degree `order` in the
distortion parameters. The common zero set is the cancellation locus at this
order only; for an activated channel every preceding order must be absorbed.
"""
function leading_obstruction(name::AbstractString, space::ElementSpace,
        fam::MapFamily; order::Integer=1)
    f = MONOMIALS[name](fam.fx, fam.fy)
    term = param_part(f, fam.params, order)
    return quotient_obstruction(term, space.basis)
end

"""Nonzero quotient classes, from the affine baseline through `max_order`."""
function obstruction_hierarchy(name::AbstractString, space::ElementSpace,
        fam::MapFamily; max_order::Integer=4)
    out = Tuple{Int,Vector{Pair{Poly,Poly}}}[]
    for k in 0:max_order
        obs = leading_obstruction(name, space, fam; order=k)
        isempty(obs) || push!(out, (k, obs))
    end
    return out
end

"""The lowest order carrying an obstruction, or `nothing` through `max_order`."""
function first_obstruction(name::AbstractString, space::ElementSpace,
        fam::MapFamily; max_order::Integer=4)
    h = obstruction_hierarchy(name, space, fam; max_order=max_order)
    return isempty(h) ? nothing : first(h)
end

"""
    is_reachable(name, space, fam; max_order=4)

True when the space absorbs the pullback of the named monomial at every order
up to `max_order`, so the channel is never activated by this family.
"""
is_reachable(name::AbstractString, space::ElementSpace, fam::MapFamily;
    max_order::Integer=4) =
    first_obstruction(name, space, fam; max_order=max_order) === nothing
