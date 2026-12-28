# Gauss rules on the reference cube. Transition edges are only C0 in ξ, so
# those rules are the tensor product of two half-interval rules in ξ with full
# rules in η and ζ. The split is the one used by the Python wall experiment.

"""
    gauss_legendre(n)

Nodes and weights of the `n`-point Gauss–Legendre rule on `[-1, 1]`.
"""
function gauss_legendre(n::Integer)
    n >= 1 || throw(ArgumentError("Gauss order must be positive"))
    x = zeros(n)
    w = zeros(n)
    for i in 1:n
        z = cos(pi * (i - 0.25) / (n + 0.5))
        local pp = 0.0
        for _ in 1:100
            p0, p1 = 1.0, 0.0
            for k in 1:n
                p2 = p1
                p1 = p0
                p0 = ((2k - 1) * z * p1 - (k - 1) * p2) / k
            end
            pp = n * (z * p0 - p1) / (z * z - 1)
            dz = p0 / pp
            z -= dz
            abs(dz) < 1e-15 && break
        end
        x[i] = z
        w[i] = 2 / ((1 - z * z) * pp * pp)
    end
    perm = sortperm(x)
    return x[perm], w[perm]
end

"""
    tensor_rule(edges, order)

Reference coordinates `(nq, 3)` and weights on `[-1, 1]³`.

`edges` is `""`, `"S"`, `"N"` or `"SN"`. A nonempty pattern splits ξ at `0`.
"""
function tensor_rule(edges::AbstractString, order::Integer)
    p, w = gauss_legendre(order)
    if isempty(edges)
        px, wx = p, w
    else
        px = vcat((p .- 1) ./ 2, (p .+ 1) ./ 2)
        wx = vcat(w ./ 2, w ./ 2)
    end
    nξ, nη, nζ = length(px), length(p), length(p)
    pc = Matrix{Float64}(undef, nξ * nη * nζ, 3)
    weights = Vector{Float64}(undef, size(pc, 1))
    k = 0
    for i in 1:nξ, j in 1:nη, t in 1:nζ
        k += 1
        pc[k, 1] = px[i]
        pc[k, 2] = p[j]
        pc[k, 3] = p[t]
        weights[k] = wx[i] * w[j] * w[t]
    end
    return pc, weights
end

"""Integration rule accepted by `IntegDomain`."""
struct TensorRule <: AbstractIntegRule
    npts::Int
    param_coords::Matrix{Float64}
    weights::Matrix{Float64}
end

"""
    tensor_rule_fes(edges, order)

[`TensorRule`](@ref) for a FinEtools integration domain.
"""
function tensor_rule_fes(edges::AbstractString, order::Integer)
    pc, w = tensor_rule(edges, order)
    return TensorRule(length(w), pc, reshape(w, :, 1))
end
