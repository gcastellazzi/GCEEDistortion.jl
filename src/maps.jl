# Parametrised families of isoparametric maps on the reference square.
#
# A family exposes its two components and the distortion parameters it depends
# on, so the symmetry and obstruction machinery can act on the parameters
# without knowing how the map was built.

const dx = variable(:dx)
const dy = variable(:dy)
const cb = variable(:cb)
const ct = variable(:ct)
const tb = variable(:tb)
const tt = variable(:tt)

"""A map family: the two components and the names of its parameters."""
struct MapFamily
    name::String
    fx::Poly
    fy::Poly
    params::Vector{Symbol}
end

const N5 = (1 // 2) * (1 - ξ^2) * (1 - η)    # bottom edge bubble, η = -1
const N7 = (1 // 2) * (1 - ξ^2) * (1 + η)    # top edge bubble,    η = +1

"""Bilinear hourglass distortion of the vertices."""
const HOURGLASS = MapFamily("hourglass",
    (hsym / 2) * (ξ + dx * ξ * η),
    (hsym / 2) * (η + dy * ξ * η),
    [:dx, :dy])

"""Normal offsets of the horizontal midside nodes, serendipity shape functions."""
const CURVED_S8 = MapFamily("curved_S8",
    (hsym / 2) * ξ,
    (hsym / 2) * (η + cb * N5 + ct * N7),
    [:cb, :ct])

"""The same offsets carried by the tensor-product Q9 shape functions."""
const CURVED_Q9 = MapFamily("curved_Q9",
    (hsym / 2) * ξ,
    (hsym / 2) * (η + cb * lagrange(ξ, 0) * lagrange(η, -1)
                    + ct * lagrange(ξ, 0) * lagrange(η, 1)),
    [:cb, :ct])

"""Tangential offsets of the horizontal midside nodes."""
const TANGENTIAL = MapFamily("tangential",
    (hsym / 2) * (ξ + tb * N5 + tt * N7),
    (hsym / 2) * η,
    [:tb, :tt])

"""All three mechanisms at once, on the serendipity node set."""
const COMBINED = MapFamily("combined",
    (hsym / 2) * (ξ + dx * ξ * η + tb * N5 + tt * N7),
    (hsym / 2) * (η + dy * ξ * η + cb * N5 + ct * N7),
    [:dx, :dy, :cb, :ct, :tb, :tt])

"""A transition element whose single midside node slides along its own edge."""
const TRANSITION_OFFSET = MapFamily("transition_offset",
    (hsym / 2) * (ξ + dx * ξ * η + tb * N5),
    (hsym / 2) * (η + dy * ξ * η),
    [:dx, :dy, :tb])

const FAMILIES = Dict(m.name => m for m in
    (HOURGLASS, CURVED_S8, CURVED_Q9, TANGENTIAL, COMBINED, TRANSITION_OFFSET))
