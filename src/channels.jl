# Monomial residuals and the local Gram operator.
#
# Two projections are supported. `:nodal` is the interpolation operator of the
# original construction and needs a nodal set; `:h1` is the H1-orthogonal
# projection, defined for any trial space and therefore also for spaces with
# internal modes.
#
# Every published channel is a Taylor coefficient in the distortion
# parameters, so `order` is the degree at which the expansion is cut. The only
# non-polynomial step is `1/\det J`, which `inv_series` expands.

"""Physical monomials of degree two and three, by name."""
const MONOMIALS = Dict{String,Function}(
    "x2"  => (a, b) -> a^2,
    "xy"  => (a, b) -> a * b,
    "y2"  => (a, b) -> b^2,
    "x3"  => (a, b) -> a^3,
    "x2y" => (a, b) -> a^2 * b,
    "xy2" => (a, b) -> a * b^2,
    "y3"  => (a, b) -> b^3)

const QUADRATIC_CHANNELS = ["x2", "xy", "y2"]
const CUBIC_CHANNELS = ["x3", "x2y", "xy2", "y3"]

"""Jacobian, its determinant and its adjugate."""
function jacobian(fam::MapFamily)
    J = [derivative(fam.fx, :ξ) derivative(fam.fx, :η);
         derivative(fam.fy, :ξ) derivative(fam.fy, :η)]
    detJ = J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]
    adj = [J[2, 2] -J[1, 2]; -J[2, 1] J[1, 1]]
    return J, detJ, adj
end

"""Rational value of a polynomial that is constant after substitution."""
function rational_value(p::Poly)
    iszero(p) && return zero(Rational{BigInt})
    length(p.terms) == 1 || error("not a constant")
    e, c = first(p.terms)
    all(iszero, e) || error("not a constant")
    return c
end

"""The basis of `space` evaluated at its nodes, as an exact rational matrix."""
function nodal_matrix(space::ElementSpace)
    n = length(space.basis)
    V = Matrix{Rational{BigInt}}(undef, n, n)
    for (i, (a, b)) in enumerate(space.nodes)
        for j in 1:n
            V[i, j] = rational_value(evaluate(space.basis[j], :ξ => a, :η => b))
        end
    end
    return V
end

"""Nodal interpolant of `f` in `space`."""
function nodal_interpolant(f::Poly, space::ElementSpace)
    has_nodal_interpolant(space) ||
        error("$(space.name) has no nodal interpolant; use projection = :h1")
    V = nodal_matrix(space)
    rhs = [evaluate(f, :ξ => a, :η => b) for (a, b) in space.nodes]
    W = Base.inv(V)
    out = Poly()
    for j in eachindex(space.basis)
        c = Poly()
        for i in eachindex(rhs)
            iszero(W[j, i]) && continue
            c = c + W[j, i] * rhs[i]
        end
        out = out + c * space.basis[j]
    end
    return out
end

"""`∫ (∇u)ᵀ adj adjᵀ (∇v) / det J` over the reference square, as a series in the parameters."""
function h1_product(u::Poly, v::Poly, detinv::Poly, adj::Matrix{Poly},
        params, order::Integer)
    gu = [derivative(u, :ξ), derivative(u, :η)]
    gv = [derivative(v, :ξ), derivative(v, :η)]
    au = [adj[1, 1] * gu[1] + adj[2, 1] * gu[2], adj[1, 2] * gu[1] + adj[2, 2] * gu[2]]
    av = [adj[1, 1] * gv[1] + adj[2, 1] * gv[2], adj[1, 2] * gv[1] + adj[2, 2] * gv[2]]
    num = au[1] * av[1] + au[2] * av[2]
    integrand = truncate_params(num * detinv, params, order)
    return integrate_box(integrand, :ξ, :η)
end

"""
    h1_projection(f, space, fam; order)

H1-orthogonal projection of `f` onto `space` in the physical metric, as a
series in the distortion parameters. The constant mode has zero gradient and
is therefore undetermined; its coefficient is set to zero.
"""
function h1_projection(f::Poly, space::ElementSpace, fam::MapFamily; order::Integer)
    _, detJ, adj = jacobian(fam)
    detinv = inv_series(detJ, fam.params, order)
    keep = [i for i in eachindex(space.basis)
            if !(iszero(derivative(space.basis[i], :ξ)) &&
                 iszero(derivative(space.basis[i], :η)))]
    n = length(keep)
    A = Matrix{Poly}(undef, n, n)
    rhs = Vector{Poly}(undef, n)
    for i in 1:n
        rhs[i] = h1_product(space.basis[keep[i]], f, detinv, adj, fam.params, order)
        for j in i:n
            A[i, j] = h1_product(space.basis[keep[i]], space.basis[keep[j]],
                                 detinv, adj, fam.params, order)
            A[j, i] = A[i, j]
        end
    end
    # Split A into its parameter-free part and the rest, then invert by series.
    A0 = [rational_value(param_part(A[i, j], fam.params, 0)) for i in 1:n, j in 1:n]
    B = Base.inv(A0)
    dA = [A[i, j] - Poly(A0[i, j]) for i in 1:n, j in 1:n]
    applyB(v) = [sum((B[i, j] * v[j] for j in 1:n); init = Poly()) for i in 1:n]
    applydA(v) = [truncate_params(sum((dA[i, j] * v[j] for j in 1:n); init = Poly()),
                                  fam.params, order) for i in 1:n]
    c = applyB(rhs)
    term = c
    for _ in 1:order
        term = applyB(applydA(term))
        term = [truncate_params(-t, fam.params, order) for t in term]
        all(iszero, term) && break
        c = [c[i] + term[i] for i in 1:n]
    end
    out = Poly()
    for (i, k) in enumerate(keep)
        out = out + c[i] * space.basis[k]
    end
    return out
end

"""
    channel_residual(name, space, fam; projection=:nodal, order)

`m - Π_K m` for the named physical monomial, in reference coordinates.
"""
function channel_residual(name::AbstractString, space::ElementSpace, fam::MapFamily;
        projection::Symbol=:nodal, order::Integer=4)
    f = MONOMIALS[name](fam.fx, fam.fy)
    if projection === :nodal
        return f - nodal_interpolant(f, space)
    elseif projection === :h1
        return f - h1_projection(f, space, fam; order=order)
    end
    error("projection must be :nodal or :h1")
end

"""
    gram_entry(mi, mj, space, fam; projection=:nodal, order)

`(G_K)_{ij}` in the H1 seminorm, truncated at total degree `order` in the
distortion parameters.
"""
function gram_entry(mi::AbstractString, mj::AbstractString, space::ElementSpace,
        fam::MapFamily; projection::Symbol=:nodal, order::Integer=2)
    _, detJ, adj = jacobian(fam)
    detinv = inv_series(detJ, fam.params, order)
    ri = channel_residual(mi, space, fam; projection=projection, order=order)
    rj = channel_residual(mj, space, fam; projection=projection, order=order)
    return h1_product(ri, rj, detinv, adj, fam.params, order)
end

"""The Gram matrix on the named channels."""
function gram_matrix(names, space::ElementSpace, fam::MapFamily;
        projection::Symbol=:nodal, order::Integer=2)
    n = length(names)
    G = Matrix{Poly}(undef, n, n)
    for i in 1:n, j in i:n
        G[i, j] = gram_entry(names[i], names[j], space, fam;
                             projection=projection, order=order)
        G[j, i] = G[i, j]
    end
    return G
end
