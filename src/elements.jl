# Element spaces on the reference square, as spans.
#
# A space carries a basis and, when it admits one, a nodal set. Spaces with
# internal modes have no nodal interpolant and are projected instead. For the
# transition elements only the span matters, so the corner corrections of the
# usual nodal construction are irrelevant: adding an edge bubble to the
# bilinear span gives the same space.

const ξ = variable(:ξ)
const η = variable(:η)
const hsym = variable(:h)

"""Quadratic Lagrange polynomial on the nodes `-1, 0, 1`."""
function lagrange(s::Poly, k::Integer)
    k == -1 && return (1 // 2) * s * (s - 1)
    k == 0 && return 1 - s^2
    return (1 // 2) * s * (s + 1)
end

const CORNERS = [(-1 // 1, -1 // 1), (1 // 1, -1 // 1), (1 // 1, 1 // 1), (-1 // 1, 1 // 1)]
const MIDSIDES = [(0 // 1, -1 // 1), (1 // 1, 0 // 1), (0 // 1, 1 // 1), (-1 // 1, 0 // 1)]
const CENTER = [(0 // 1, 0 // 1)]

"""A trial space: a spanning basis and, optionally, a nodal set."""
struct ElementSpace
    name::String
    basis::Vector{Poly}
    nodes::Union{Nothing,Vector{Tuple{Rational{Int},Rational{Int}}}}
end

"""True when the space has as many nodes as basis functions."""
has_nodal_interpolant(s::ElementSpace) =
    s.nodes !== nothing && length(s.nodes) == length(s.basis)

const Q4 = ElementSpace("Q4", [Poly(1), ξ, η, ξ * η], CORNERS)

const S8 = ElementSpace("S8",
    [Poly(1), ξ, η, ξ * η, ξ^2, η^2, ξ^2 * η, ξ * η^2],
    vcat(CORNERS, MIDSIDES))

const Q9 = ElementSpace("Q9",
    [Poly(1), ξ, η, ξ * η, ξ^2, η^2, ξ^2 * η, ξ * η^2, ξ^2 * η^2],
    vcat(CORNERS, MIDSIDES, CENTER))

"""Bilinear space with the Wilson internal modes; no nodal interpolant."""
const Q4B = ElementSpace("Q4B", [Poly(1), ξ, η, ξ * η, 1 - ξ^2, 1 - η^2], nothing)

const EDGE_BUBBLE = Dict(
    'S' => (1 // 2) * (1 - ξ^2) * (1 - η),
    'N' => (1 // 2) * (1 - ξ^2) * (1 + η),
    'E' => (1 // 2) * (1 - η^2) * (1 + ξ),
    'W' => (1 // 2) * (1 - η^2) * (1 - ξ))

const EDGE_NODE = Dict('S' => (0 // 1, -1 // 1), 'N' => (0 // 1, 1 // 1),
                       'E' => (1 // 1, 0 // 1), 'W' => (-1 // 1, 0 // 1))

"""Bilinear space with midside nodes on the named edges, `'S'`, `'N'`, `'E'`, `'W'`."""
function transition_space(edges)
    e = collect(edges)
    name = "T" * string(4 + length(e)) * "_" * String(e)
    basis = vcat([Poly(1), ξ, η, ξ * η], [EDGE_BUBBLE[c] for c in e])
    nodes = vcat(CORNERS, [EDGE_NODE[c] for c in e])
    return ElementSpace(name, basis, nodes)
end

const T5_S = transition_space("S")
const T6_SN = transition_space("SN")
const T6_SE = transition_space("SE")
const T7_SNE = transition_space("SNE")

const SPACES = Dict(s.name => s for s in
    (Q4, S8, Q9, Q4B, T5_S, T6_SN, T6_SE, T7_SNE))
