# Piecewise bilinear 2:1 quadrilaterals.
#
# The edge hat is (1 - |t|) on the refined side, with half of it removed from
# each corner, so the trace on that side is the pair of fine Q4 traces. The
# kink is at the midside parameter. Quadrature is split there and never samples
# it; the one-sided derivative at the kink is taken as zero, as in the wall
# element. Node order is the four Q4 corners, then the midside nodes of the
# refined edges in the order S, N, E, W.

const Q4_CORNERS = Float64[-1 -1; 1 -1; 1 1; -1 1]

"""Edge letters sorted into the order S, N, E, W."""
function canon_edges(edges::AbstractString)
    bad = setdiff(collect(edges), ['S', 'N', 'E', 'W'])
    isempty(bad) || throw(ArgumentError("unknown transition edge $(String(bad))"))
    return String([c for c in "SNEW" if occursin(c, edges)])
end

"""Reference nodes, one per row."""
function qnodes(edges::AbstractString)
    edges = canon_edges(edges)
    nodes = copy(Q4_CORNERS)
    for c in edges
        mid = if c == 'S'
            [0.0 -1.0]
        elseif c == 'N'
            [0.0 1.0]
        elseif c == 'E'
            [1.0 0.0]
        else
            [-1.0 0.0]
        end
        nodes = vcat(nodes, mid)
    end
    return nodes
end

function _abs_slope(t)
    return t > 0 ? -1.0 : (t < 0 ? 1.0 : 0.0)
end

"""
    qshapes(edges, ξ, η)

Shape values and reference derivatives `G[a, 1] = ∂N/∂ξ`, `G[a, 2] = ∂N/∂η`.
"""
function qshapes(edges::AbstractString, ξ::Real, η::Real)
    edges = canon_edges(edges)
    ξ, η = float(ξ), float(η)
    n = 4 + length(edges)
    N = zeros(n)
    G = zeros(n, 2)
    for (a, (sx, sy)) in enumerate(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)))
        N[a] = (1 + sx * ξ) * (1 + sy * η) / 4
        G[a, 1] = sx * (1 + sy * η) / 4
        G[a, 2] = sy * (1 + sx * ξ) / 4
    end
    hx, hy = 1 - abs(ξ), 1 - abs(η)
    dhx, dhy = _abs_slope(ξ), _abs_slope(η)
    slot = 5
    for c in edges
        if c == 'S' || c == 'N'
            sy = c == 'S' ? -1.0 : 1.0
            φ = hx * (1 + sy * η) / 2
            φξ = dhx * (1 + sy * η) / 2
            φη = sy * hx / 2
            ends = c == 'S' ? (1, 2) : (4, 3)
        else
            sx = c == 'E' ? 1.0 : -1.0
            φ = hy * (1 + sx * ξ) / 2
            φξ = sx * hy / 2
            φη = dhy * (1 + sx * ξ) / 2
            ends = c == 'E' ? (2, 3) : (1, 4)
        end
        for a in ends
            N[a] -= φ / 2
            G[a, 1] -= φξ / 2
            G[a, 2] -= φη / 2
        end
        N[slot] = φ
        G[slot, 1] = φξ
        G[slot, 2] = φη
        slot += 1
    end
    return N, G
end

"""Split Gauss rule on the reference square. A refined edge splits its parameter."""
function qrule(edges::AbstractString, order::Integer)
    edges = canon_edges(edges)
    order >= 1 || throw(ArgumentError("order >= 1"))
    p, w = gauss_legendre(order)
    function axis(split::Bool)
        split || return p, w
        return vcat((p .- 1) ./ 2, (p .+ 1) ./ 2), vcat(w ./ 2, w ./ 2)
    end
    px, wx = axis(occursin('S', edges) || occursin('N', edges))
    py, wy = axis(occursin('E', edges) || occursin('W', edges))
    nq = length(px) * length(py)
    pc = Matrix{Float64}(undef, nq, 2)
    weights = Vector{Float64}(undef, nq)
    k = 0
    for i in eachindex(px), j in eachindex(py)
        k += 1
        pc[k, 1] = px[i]
        pc[k, 2] = py[j]
        weights[k] = wx[i] * wy[j]
    end
    return TensorRule(nq, pc, reshape(weights, :, 1))
end

macro _qset(NAME, N)
    return esc(quote
        mutable struct $NAME{IT} <: AbstractFESet2Manifold{$N}
            conn::Vector{NTuple{$N,IT}}
            label::Vector{IT}
            delegateof::Any
            function $NAME(conn::AbstractMatrix{IT}) where {IT<:Integer}
                self = new{IT}(NTuple{$N,IT}[], IT[], nothing)
                fromarray!(self, conn)
                setlabel!(self, zero(IT))
                return self
            end
        end
    end)
end

@_qset FESetQTE 5
@_qset FESetQTW 5
@_qset FESetQTEW 6

"""FinEtools set for `""`, `"E"`, `"W"` or `"EW"`."""
function qset(edges::AbstractString, conn::AbstractMatrix{<:Integer})
    edges = canon_edges(edges)
    return if edges == ""
        FESetQ4(conn)
    elseif edges == "E"
        FESetQTE(conn)
    elseif edges == "W"
        FESetQTW(conn)
    elseif edges == "EW"
        FESetQTEW(conn)
    else
        throw(ArgumentError("edge pattern $edges is not used by the inclusion refinement"))
    end
end

for (T, edges) in ((:FESetQTE, "E"), (:FESetQTW, "W"), (:FESetQTEW, "EW"))
    @eval function bfun(self::$T, param_coords::Vector{FT}) where {FT<:Number}
        N, _ = qshapes($edges, param_coords[1], param_coords[2])
        return reshape(N, :, 1)
    end
    @eval function bfundpar(self::$T, param_coords::Vector{FT}) where {FT<:Number}
        _, G = qshapes($edges, param_coords[1], param_coords[2])
        return G
    end
end
