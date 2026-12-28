# Straight-edged 2:1 transition hexahedra.
#
# On the reference square the bilinear basis is enriched by
#     b_S = (1 - |ξ|) (1 - η) / 2,    b_N = (1 - |ξ|) (1 + η) / 2,
# and half of the added function is removed from each endpoint of that edge.
# Extrusion by (1 ± ζ) / 2 gives 10 nodes for one refined side and 12 for two.
# The first eight nodes are the FinEtools H8 corners, so an unrefined cell is
# exactly FESetH8. Midpoint nodes follow, south then north, bottom then top.
#
# The derivative of |ξ| jumps at ξ = 0. Quadrature never samples that plane.
# At ξ = 0 exactly, the derivative is taken as zero, which is the same
# convention as `sign(0)` in the Python reference.

"""Corner nodes of the H8 hexahedron, bottom face then top face."""
const H8_CORNERS = Float64[
    -1 -1 -1
     1 -1 -1
     1  1 -1
    -1  1 -1
    -1 -1  1
     1 -1  1
     1  1  1
    -1  1  1
]

"""`""`, `"S"`, `"N"` and `"SN"` are the supported edge patterns."""
function check_edges(edges::AbstractString)
    edges in ("", "S", "N", "SN") ||
        throw(ArgumentError("edges must be \"\", \"S\", \"N\" or \"SN\", got \"$edges\""))
    return edges
end

"""Number of nodes of a transition pattern."""
transition_nnodes(edges::AbstractString) = 8 + 2 * count(c -> c == 'S' || c == 'N', check_edges(edges))

"""
    reference_nodes(edges)

Reference coordinates, one node per row, in the order used by the basis.
"""
function reference_nodes(edges::AbstractString)
    check_edges(edges)
    nodes = copy(H8_CORNERS)
    occursin('S', edges) && (nodes = vcat(nodes, [0.0 -1.0 -1.0; 0.0 -1.0 1.0]))
    occursin('N', edges) && (nodes = vcat(nodes, [0.0  1.0 -1.0; 0.0  1.0 1.0]))
    return nodes
end

function _layer!(N, G, a, φ, φξ, φη, ζ, top::Bool)
    wz = top ? (1 + ζ) / 2 : (1 - ζ) / 2
    dz = top ? 0.5 : -0.5
    N[a] += φ * wz
    G[a, 1] += φξ * wz
    G[a, 2] += φη * wz
    G[a, 3] += φ * dz
    return nothing
end

"""Put one planar function on the bottom node `a` and the top node `a + 4`."""
function _extrude!(N, G, a, φ, φξ, φη, ζ)
    _layer!(N, G, a, φ, φξ, φη, ζ, false)
    _layer!(N, G, a + 4, φ, φξ, φη, ζ, true)
    return nothing
end

"""
    shapes(edges, ξ, η, ζ)

Shape values `N[a]` and reference derivatives `G[a, d] = ∂N_a / ∂ξ_d`.
"""
function shapes(edges::AbstractString, ξ::Real, η::Real, ζ::Real)
    check_edges(edges)
    ξ, η, ζ = float(ξ), float(η), float(ζ)
    N = zeros(transition_nnodes(edges))
    G = zeros(length(N), 3)
    for (a, (sx, sy)) in enumerate(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)))
        φ = (1 + sx * ξ) * (1 + sy * η) / 4
        _extrude!(N, G, a, φ, sx * (1 + sy * η) / 4, sy * (1 + sx * ξ) / 4, ζ)
    end
    slot = 9
    h = 1 - abs(ξ)
    dh = ξ > 0 ? -1.0 : (ξ < 0 ? 1.0 : 0.0)
    for edge in ('S', 'N')
        occursin(edge, edges) || continue
        sy = edge == 'S' ? -1.0 : 1.0
        φ = h * (1 + sy * η) / 2
        φξ = dh * (1 + sy * η) / 2
        φη = sy * h / 2
        c1, c2 = edge == 'S' ? (1, 2) : (3, 4)
        _extrude!(N, G, c1, -φ / 2, -φξ / 2, -φη / 2, ζ)
        _extrude!(N, G, c2, -φ / 2, -φξ / 2, -φη / 2, ζ)
        _layer!(N, G, slot, φ, φξ, φη, ζ, false)
        _layer!(N, G, slot + 1, φ, φξ, φη, ζ, true)
        slot += 2
    end
    return N, G
end

# FinEtools dispatches `bfun` and `bfundpar` on the element type. One concrete
# set is used for each edge pattern so a mesh can mix H8, one-sided and
# two-sided transitions.

macro _feset(NAME, N)
    return esc(quote
        mutable struct $NAME{IT} <: AbstractFESet3Manifold{$N}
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

@_feset FESetWTS 10
@_feset FESetWTN 10
@_feset FESetWTSN 12

"""Edge pattern carried by a transition element set. H8 has no transition edge."""
transition_edges(::FESetH8) = ""
transition_edges(::FESetWTS) = "S"
transition_edges(::FESetWTN) = "N"
transition_edges(::FESetWTSN) = "SN"

for (T, edges) in ((:FESetWTS, "S"), (:FESetWTN, "N"), (:FESetWTSN, "SN"))
    @eval function bfun(self::$T, param_coords::Vector{FT}) where {FT<:Number}
        N, _ = shapes($edges, param_coords[1], param_coords[2], param_coords[3])
        return reshape(N, :, 1)
    end
    @eval function bfundpar(self::$T, param_coords::Vector{FT}) where {FT<:Number}
        _, G = shapes($edges, param_coords[1], param_coords[2], param_coords[3])
        return G
    end
end

"""
    element_set(edges, conn)

FinEtools element set for a connectivity matrix of one edge pattern.
"""
function element_set(edges::AbstractString, conn::AbstractMatrix{<:Integer})
    check_edges(edges)
    return if edges == ""
        FESetH8(conn)
    elseif edges == "S"
        FESetWTS(conn)
    elseif edges == "N"
        FESetWTN(conn)
    else
        FESetWTSN(conn)
    end
end
