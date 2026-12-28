# Symmetries of the reference square and equivariance of the Gram operator.
#
# A symmetry is a pair `(g, Q)`: `g` acts on the reference coordinates and `Q`
# is the orthogonal map it induces on the physical frame. A map family is
# compatible with the symmetry when `Q ∘ F ∘ g^{-1}` is the same family with
# substituted parameters. The substitutions are declared and then verified by
# `check_family_action`, so nothing rests on a hand derivation.

"""A symmetry: a substitution of the reference coordinates and a physical rotation."""
struct Symmetry
    name::String
    ref::Dict{Symbol,Poly}
    Q::Matrix{Rational{BigInt}}
end

const REFLECT_ETA = Symmetry("reflect_eta", Dict(:η => -η),
                             Rational{BigInt}[1 0; 0 -1])
const REFLECT_XI = Symmetry("reflect_xi", Dict(:ξ => -ξ),
                            Rational{BigInt}[-1 0; 0 1])
const SWAP_DIAG = Symmetry("swap_diag", Dict(:ξ => η, :η => ξ),
                           Rational{BigInt}[0 1; 1 0])

const GENERATORS = [REFLECT_ETA, REFLECT_XI, SWAP_DIAG]

"""Matrix `M` with `m_i(Q x) = Σ_j M_ij m_j(x)` on the named monomials."""
function monomial_matrix(sym::Symmetry, names)
    xv = variable(:xphys)
    yv = variable(:yphys)
    qx = sym.Q[1, 1] * xv + sym.Q[1, 2] * yv
    qy = sym.Q[2, 1] * xv + sym.Q[2, 2] * yv
    n = length(names)
    M = zeros(Rational{BigInt}, n, n)
    for i in 1:n
        img = MONOMIALS[names[i]](qx, qy)
        for j in 1:n
            base = MONOMIALS[names[j]](xv, yv)
            key = first(collect_in(base, (:xphys, :yphys)))[1]
            M[i, j] = rational_coefficient(img, (:xphys, :yphys), key)
        end
    end
    return M
end

"""Declared action of each symmetry on the parameters of a family."""
const PARAM_ACTION = Dict{Tuple{String,String},Dict{Symbol,Poly}}(
    ("hourglass", "reflect_eta") => Dict(:dx => -dx, :dy => dy),
    ("hourglass", "reflect_xi")  => Dict(:dx => dx,  :dy => -dy),
    ("hourglass", "swap_diag")   => Dict(:dx => dy,  :dy => dx),
    ("curved_S8", "reflect_eta") => Dict(:cb => -ct, :ct => -cb),
    ("curved_S8", "reflect_xi")  => Dict(:cb => cb,  :ct => ct),
    ("curved_Q9", "reflect_eta") => Dict(:cb => -ct, :ct => -cb),
    ("curved_Q9", "reflect_xi")  => Dict(:cb => cb,  :ct => ct),
    ("tangential", "reflect_eta") => Dict(:tb => tt, :tt => tb),
    ("tangential", "reflect_xi")  => Dict(:tb => -tb, :tt => -tt))

"""The parameter substitution of `sym` on `fam`, or `nothing` when undeclared."""
param_substitution(fam::MapFamily, sym::Symmetry) =
    get(PARAM_ACTION, (fam.name, sym.name), nothing)

"""Verify that `Q ∘ F ∘ g^{-1}` is the family with substituted parameters."""
function check_family_action(fam::MapFamily, sym::Symmetry)
    sub = param_substitution(fam, sym)
    sub === nothing && return nothing
    fx = substitute_simul(fam.fx, sym.ref)
    fy = substitute_simul(fam.fy, sym.ref)
    gx = sym.Q[1, 1] * fx + sym.Q[1, 2] * fy
    gy = sym.Q[2, 1] * fx + sym.Q[2, 2] * fy
    tx = substitute_simul(fam.fx, sub)
    ty = substitute_simul(fam.fy, sub)
    return iszero(gx - tx) && iszero(gy - ty)
end

"""Is the trial space mapped onto itself by the reference substitution?"""
function space_is_invariant(space::ElementSpace, sym::Symmetry)
    imgs = [substitute_simul(b, sym.ref) for b in space.basis]
    keys_ = monomial_keys(vcat(space.basis, imgs), (:ξ, :η))
    A = Rational{BigInt}[rational_coefficient(b, (:ξ, :η), k)
                         for k in keys_, b in space.basis]
    for im in imgs
        rhs = Rational{BigInt}[rational_coefficient(im, (:ξ, :η), k) for k in keys_]
        R, piv = rref(hcat(A, rhs))
        # Inconsistent when the augmented column is itself a pivot.
        size(A, 2) + 1 in piv && return false
    end
    return true
end

"""Test `G(γ(p)) = M G(p) Mᵀ` for one symmetry."""
function check_gram_equivariance(names, space::ElementSpace, fam::MapFamily,
        sym::Symmetry; order::Integer=2, projection::Symbol=:nodal)
    sub = param_substitution(fam, sym)
    sub === nothing && return nothing
    G = gram_matrix(names, space, fam; projection=projection, order=order)
    M = monomial_matrix(sym, names)
    n = length(names)
    lhs = [substitute_simul(G[i, j], sub) for i in 1:n, j in 1:n]
    rhs = Matrix{Poly}(undef, n, n)
    for i in 1:n, j in 1:n
        acc = Poly()
        for a in 1:n, b in 1:n
            (iszero(M[i, a]) || iszero(M[j, b])) && continue
            acc = acc + (M[i, a] * M[j, b]) * G[a, b]
        end
        rhs[i, j] = acc
    end
    ok = all(iszero(lhs[i, j] - rhs[i, j]) for i in 1:n, j in 1:n)
    return (ok, G, lhs, rhs)
end
